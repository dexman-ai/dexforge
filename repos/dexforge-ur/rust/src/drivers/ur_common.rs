//! Shared closed-form IK for the Universal Robots arms (UR5e, UR3e).
//!
//! Both arms use the `ssik` solver `ikgeo.three_parallel` (tier 0): subproblem
//! **SP6** for the coupled wrist/shoulder pair `(q1, q5)`, followed by the
//! inlined `SP1 + SP3 + SP1` chain for the remaining joints. SP6 reduces to
//! intersecting two conics, which produces a quartic solved through the
//! companion-matrix eigenvalue routine in [`dexhal::math::ssik_core`].
//!
//! The generated `_solve_algebraic` blocks of `ur5_ik.py` and `ur3e_ik.py` are
//! identical except for a handful of geometry literals, gathered here in
//! [`Model`]. The artifacts' rounding residue (such as `6.12e-17` for
//! `cos(pi/2)`) is snapped to exact zeros and ones and folded away, so each arm
//! reproduces its reference dataset to rounding rather than bit for bit. Each
//! arm's `ik_solver` supplies its `const MODEL`.
//!
//! [`solve`] hands the raw candidates to the shared 6-DOF post-process
//! [`finish6`] (FK closure / refinement, dedup, limits, seed sort, truncate).
//!
//! # Hand translation, not generated (note for coding agents)
//!
//! Nothing in this file or in the arms' `MODEL` constants is generated. The
//! artifact's `_solve_algebraic` is ~50 lines of straight-line code, so the
//! `sp6` family has `generate_code=False` in `codegen/ssik_artifact.py` and
//! the block is ported by hand. Consequences:
//!
//! - **New UR arm:** diff its `<arm>_ik.py` `_solve_algebraic` against
//!   `ur5_ik.py`. If only geometry literals differ, add an `ik_solver.rs` with
//!   a `const MODEL` copied from its artifact (including the derived
//!   `q3_r_sq` / `q3_rhs0` SP3 literals) and call [`solve`] /
//!   [`solve_algebraic`]. Do not add a `generate_code.py` or a per-arm copy
//!   of this solver. If the structure differs, extend this file deliberately
//!   rather than forking it.
//! - **Edits here** (including ssik upgrades that change `_solve_algebraic`,
//!   see `codegen/upgrade_ssik_version.md` §4.2): re-port by hand and keep
//!   every expression traceable to the artifact. The residue snapping above
//!   (`q3_phi = PI`, dropped `0 * x` terms, `H_SP` / `K_SP` axes) was also
//!   done by hand, so re-apply it to any re-ported formula. No regenerate-and-
//!   diff check exists; the only guard is both arms' reference datasets
//!   (`cargo test` in `repos/dexforge-ur/rust`), so run them after any change.

use nalgebra::SMatrix;

use dexhal::math::closed_form::finish6;
use dexhal::math::ssik_core::sp6_solve;
use dexhal::math::tolerances::TolerancePolicy;
use dexhal::math::ArmModel;

use core::f64::consts::PI;

const TWO_PI: f64 = 2.0 * PI;

/// Capacity of the raw algebraic candidate buffer (up to 4 SP6 roots x 2
/// elbow branches).
pub const MAX_CANDIDATES: usize = 8;

/// Per-arm geometry literals of the generated `_solve_algebraic` block.
pub struct Model {
    /// Shoulder height `d1` (`p_16_z` offset and the `d_inner_z` constant).
    pub d1: f64,
    /// Shoulder offset `d4` (SP6 `d2` argument).
    pub d4: f64,
    /// Wrist-1 offset `d5` (`d_inner_x`, `d_inner_z`).
    pub d5: f64,
    /// Wrist-2 offset `d6` (SP6 input `-p[5]` and the `d_inner` block).
    pub d6: f64,
    /// Upper-arm length `a2` (constant term of `q2_x3`).
    pub a2: f64,
    /// Forearm length `a3` (`q2_x2`, `q2_x3`).
    pub a3: f64,
    /// SP3 radius squared for `q3`.
    pub q3_r_sq: f64,
    /// Constant term of the SP3 right-hand side for `q3`.
    pub q3_rhs0: f64,
}

/// Every inverse-kinematics solution of the arm `A` described by `m` — the
/// `ik_all` path: raw candidates from [`solve_algebraic`] through [`finish6`].
/// Never early-exits; single solutions come from `single::six_dof_one`.
#[allow(clippy::too_many_arguments)]
pub fn solve<A: ArmModel<6, MAX>, const MAX: usize>(
    m: &Model,
    t: &SMatrix<f64, 4, 4>,
    max_solutions: Option<usize>,
    q_seed: Option<&[f64; 6]>,
    respect_limits: bool,
    allow_refinement: bool,
    policy: TolerancePolicy,
    refinement_max_iters: usize,
) -> [Option<[f64; 6]>; MAX] {
    let mut cands = [[0.0f64; 6]; MAX_CANDIDATES];
    let n = solve_algebraic(m, t, &mut cands, policy);
    finish6::<A, MAX>(
        &cands[..n],
        t,
        max_solutions,
        q_seed,
        respect_limits,
        allow_refinement,
        policy,
        refinement_max_iters,
    )
}

// ---------------------------------------------------------------------------
// Algebraic candidate generation (port of `_solve_algebraic`)
// ---------------------------------------------------------------------------

/// Fills `out` with the raw algebraic IK candidates of the arm described by
/// `m` and returns the count (at most [`MAX_CANDIDATES`]). The body is the
/// artifact's generated code with the rounding residue folded away.
pub fn solve_algebraic(
    m: &Model,
    t: &SMatrix<f64, 4, 4>,
    out: &mut [[f64; 6]; MAX_CANDIDATES],
    policy: TolerancePolicy,
) -> usize {
    let r_00 = t[(0, 0)];
    let r_01 = t[(0, 1)];
    let r_02 = t[(0, 2)];
    let r_10 = t[(1, 0)];
    let r_11 = t[(1, 1)];
    let r_12 = t[(1, 2)];
    let r_22 = t[(2, 2)];
    let p_x = t[(0, 3)];
    let p_y = t[(1, 3)];
    let p_z = t[(2, 3)];

    let mut count = 0usize;

    // T_target-derived SP6 inputs.
    let p_16_x = p_x;
    let p_16_y = p_y;
    let p_16_z = p_z - m.d1;

    const H_SP: [f64; 3] = [0.0, -1.0, 0.0];
    const K_SP: [f64; 3] = [0.0, 0.0, -1.0];
    const NEG_AXES_5: [f64; 3] = [0.0, 1.0, 0.0];

    let p_16 = [p_16_x, p_16_y, p_16_z];
    let neg_p_5 = [0.0, m.d6, 0.0];
    let r_06_axes5 = [r_02, r_12, r_22];
    let h_sp = [H_SP; 4];
    let k_sp = [K_SP; 4];
    let p_sp = [p_16, neg_p_5, r_06_axes5, NEG_AXES_5];

    let mut theta15 = [(0.0f64, 0.0f64); 4];
    let n15 = sp6_solve(&h_sp, &k_sp, &p_sp, m.d4, 0.0, policy.subproblem_numerical, policy.subproblem_degeneracy, &mut theta15);

    for &(q1, q5) in theta15.iter().take(n15) {
        let s1 = libm::sin(q1);
        let c1 = libm::cos(q1);
        let s5 = libm::sin(q5);
        let c5 = libm::cos(q5);
        // SP1 for theta14 = q2+q3+q4 (sum of parallel-axis rotations).
        let theta14 = libm::atan2(-s5*r_22, -s5*(c1*r_02 + s1*r_12));
        // SP1 for q6 (wrist roll-2): closed-form atan2.
        let q6 = libm::atan2(-s5*(r_01*s1 - r_11*c1), s5*(r_00*s1 - r_10*c1));
        // d_inner = r_01.T @ p_16 - p[1] - r_14 @ r_45 @ p[5] - r_14 @ p[4]
        let s14 = libm::sin(theta14);
        let c14 = libm::cos(theta14);
        let d_inner_x = -m.d5*s14 + c1*p_x + s1*p_y + m.d6*s5*c14;
        let d_inner_y = c1*p_y - s1*p_x + m.d6*c5;
        let d_inner_z = m.d6*s5*s14 + m.d5*c14 + p_z - m.d1;
        let d_elbow = libm::sqrt(d_inner_x*d_inner_x + d_inner_y*d_inner_y + d_inner_z*d_inner_z);
        // SP3 for q3 (elbow): reduces to SP4 with d_elbow target.
        let q3_r_sq = m.q3_r_sq;
        let q3_rhs = m.q3_rhs0 - 0.5 * d_elbow * d_elbow;
        let q3_phi = PI;
        let theta_q3_plus;
        let theta_q3_minus;
        if q3_r_sq < policy.axis_parallel * policy.axis_parallel {
            theta_q3_plus = 0.0;
            theta_q3_minus = 0.0;
        } else {
            let q3_r = libm::sqrt(q3_r_sq);
            if libm::fabs(q3_rhs) > q3_r + policy.subproblem_feasibility {
                let p = if q3_rhs > 0.0 { q3_phi } else { q3_phi + PI };
                theta_q3_plus = p;
                theta_q3_minus = p;
            } else {
                let clipped = (q3_rhs / q3_r).clamp(-1.0, 1.0);
                let delta = libm::acos(clipped);
                theta_q3_plus = q3_phi + delta;
                theta_q3_minus = q3_phi - delta;
            }
        }
                // LS fallback: theta = phi (or phi + pi if rhs < 0)
        for q3 in [theta_q3_plus, theta_q3_minus] {
            // SP1 for q2 (shoulder pitch): closed-form atan2.
            let q2_x0 = libm::sin(q3);
            let q2_x1 = libm::cos(q3);
            let q2_x2 = m.a3*q2_x0;
            let q2_x3 = -m.a3*q2_x1 - m.a2;
            let q2 = libm::atan2(d_inner_x*q2_x2 + d_inner_z*q2_x3, d_inner_x*q2_x3 - d_inner_z*q2_x2);
            let q4 = libm::remainder(theta14 - q2 - q3, TWO_PI);
            if count < MAX_CANDIDATES {
                out[count] = [q1, q2, q3, q4, q5, q6];
                count += 1;
            }
        }
    }

    count
}
