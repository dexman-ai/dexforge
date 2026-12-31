//! Analytical inverse kinematics for the Doosan Robotics **A0509**.
//!
//! A hand translation of the Python `ssik` artifact `codegen/a0509_ik.py`, built
//! from `a0509.urdf` (solver `ikgeo.spherical_two_parallel`, tier 0), into a
//! deterministic, `#![no_std]`, zero-allocation Rust implementation.
//!
//! The A0509 is a Puma-class arm without offsets: joints 1 and 2 intersect,
//! joints 2 and 3 are parallel and joints 4, 5 and 6 meet at the wrist centre.
//! The artifact's `_solve_algebraic` is
//!
//! 1. **SP4 for q1** (shoulder pan) from the wrist centre `w = p - D6 * z`:
//!    two branches `q1 = atan2(-w_x, w_y) +- pi/2`;
//! 2. **SP3 for q3** (elbow), reduced to SP4: `q3 = -pi +- acos(rhs / (A2 A3))`
//!    with `rhs = (A2^2 + A3^2 - |w - D1 z0|^2) / 2`;
//! 3. **SP1 for q2** (shoulder pitch), closed-form `atan2`;
//! 4. **SP4 for q5**, then **SP1 for q4 and q6**: the ZYZ angles of
//!    `M = (Rz(q1) Ry(q2 + q3))^T R`, i.e. `q5 = +-acos(M22)`,
//!    `q4 = atan2(s5 M12, s5 M02)` and `q6 = atan2(s5 M21, -s5 M20)`.
//!
//! The artifact's rounding residue (`6.12e-17` for `cos(pi/2)`, `3.7e-33` for its
//! square, `9.6e-18` and similar products) is folded to exact zeros and ones, so
//! the solver reproduces the reference dataset to rounding rather than bit for
//! bit. The folding was checked symbolically (SymPy) against the artifact's
//! expressions, and the dataset test below is the guard after any re-port.
//!
//! [`solve`] hands the at most 8 raw candidates to the shared 6-DOF post-process
//! [`dexhal::math::closed_form::finish6`]: FK-verified to
//! [`TolerancePolicy::subproblem_numerical`], de-duplicated modulo `2*pi`,
//! limit-filtered and seed-sorted.

use core::f64::consts::PI;

use nalgebra::SMatrix;

use dexhal::math::closed_form::finish6;
use dexhal::math::single::CANDIDATES;
pub use dexhal::math::tolerances::TolerancePolicy;

use super::arm::{A0509, MAX_SOLUTIONS};

#[cfg(test)]
extern crate std;

#[cfg(test)]
static TEST_DATA: &[u8] = include_bytes!("test_data.bin");

/// Degrees of freedom of the A0509.
pub const DOF: usize = 6;

/// Base link name in the URDF.
pub const BASE_LINK: &str = "base_link";

/// End-effector link name in the URDF.
pub const EE_LINK: &str = "flange";

/// Raw algebraic candidates: 2 (q1) x 2 (q3) x 2 (q5).
pub const MAX_CANDIDATES: usize = 8;

/// Base to shoulder (joint 1/2 intersection), along z0.
const D1: f64 = 0.156;
/// Upper arm (joint 2 to joint 3).
const A2: f64 = 0.409;
/// Forearm (joint 3 to the wrist centre).
const A3: f64 = 0.367;
/// Wrist centre to flange, along the flange z axis.
const D6: f64 = 0.124;
/// `(A2 A3)^2`, the artifact's `_q3_R_sq`.
const Q3_R_SQ: f64 = 0.0225309106090000_f64;
/// `(A2^2 + A3^2) / 2`, the constant term of the artifact's `_q3_rhs`.
const Q3_RHS0: f64 = 0.150985;

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

/// Inverse kinematics — mirrors `a0509_ik.solve`; every solution (`ik_all`).
///
/// * `t` — 4x4 SE(3) target pose of `flange` in `base_link`.
/// * `max_solutions` — cap on returned solutions (post-dedup, post-limits).
///   `None` returns the full set (at most 8).
/// * `q_seed` — when `Some`, solutions are sorted by wrap-to-pi distance from
///   the seed (closest first). It does not change *which* solutions are returned.
/// * `respect_limits` — drop solutions outside `A0509::JOINT_LIMITS` (after a
///   `+-2*pi` wrap-into-limits attempt).
/// * `allow_refinement` — polish candidates that miss
///   `policy.subproblem_numerical` with the bounded analytic LM step.
/// * `policy` — FK closure and dedup tolerances.
/// * `refinement_max_iters` — maximum LM iterations when refining.
///
/// A single seeded solution is `A0509::flange_one`
/// (`dexhal::math::single::six_dof_one`).
pub fn solve(
    t: &SMatrix<f64, 4, 4>,
    max_solutions: Option<usize>,
    q_seed: Option<&[f64; 6]>,
    respect_limits: bool,
    allow_refinement: bool,
    policy: TolerancePolicy,
    refinement_max_iters: usize,
) -> [Option<[f64; 6]>; MAX_SOLUTIONS] {
    let mut cands = [[0.0f64; 6]; MAX_CANDIDATES];
    let n = solve_algebraic(t, &mut cands, policy);
    finish6::<A0509, MAX_SOLUTIONS>(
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

/// Raw (unfiltered, unpolished) closed-form IK candidates for `t`, padded to
/// [`CANDIDATES`]. The standard candidate source of `ArmModel::flange_one`:
/// refinement and acceptance are left to [`dexhal::math::single::six_dof_one`].
pub fn raw_candidates(t: &SMatrix<f64, 4, 4>, policy: TolerancePolicy) -> ([[f64; 6]; CANDIDATES], usize) {
    let mut raw = [[0.0; 6]; MAX_CANDIDATES];
    let n = solve_algebraic(t, &mut raw, policy);
    let mut out = [[0.0; 6]; CANDIDATES];
    out[..n].copy_from_slice(&raw[..n]);
    (out, n)
}

/// SP4 in the artifact's form: the two angles `phi +- acos(rhs / R)`, with the
/// least-squares fallback (`phi`, or `phi + pi` when `rhs < 0`) when the circle
/// misses, and `(0, 0)` when `R` is degenerate (the verify step drops those).
fn sp4_pair(r_sq: f64, rhs: f64, phi: f64, policy: &TolerancePolicy) -> (f64, f64) {
    if r_sq < policy.axis_parallel * policy.axis_parallel {
        return (0.0, 0.0);
    }
    let r = libm::sqrt(r_sq);
    if libm::fabs(rhs) > r + policy.subproblem_feasibility {
        let p = if rhs > 0.0 { phi } else { phi + PI };
        return (p, p);
    }
    let delta = libm::acos((rhs / r).clamp(-1.0, 1.0));
    (phi + delta, phi - delta)
}

/// Fills `out` with the raw algebraic IK candidates and returns the count (at
/// most [`MAX_CANDIDATES`]). Port of `_solve_algebraic` with the rounding
/// residue folded away; candidate order is the artifact's (q1, q3, q5 branches).
pub(crate) fn solve_algebraic(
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
    let r_20 = t[(2, 0)];
    let r_21 = t[(2, 1)];
    let r_22 = t[(2, 2)];

    // Wrist centre, and its height above the shoulder.
    let w_x = t[(0, 3)] - D6 * r_02;
    let w_y = t[(1, 3)] - D6 * r_12;
    let h = t[(2, 3)] - D6 * r_22 - D1;

    // SP4 for q1 (shoulder pan): rhs is exactly 0, so the branches are phi +- pi/2.
    let q1_x0 = -w_x;
    let q1_x1 = w_y;
    let (q1_plus, q1_minus) = sp4_pair(q1_x0 * q1_x0 + q1_x1 * q1_x1, 0.0, libm::atan2(q1_x0, q1_x1), &policy);

    // SP3 for q3 (elbow), reduced to SP4; independent of q1.
    let q3_rhs = Q3_RHS0 - 0.5 * (w_x * w_x + w_y * w_y + h * h);
    let (q3_plus, q3_minus) = sp4_pair(Q3_R_SQ, q3_rhs, -PI, &policy);

    let mut count = 0usize;
    for q1 in [q1_plus, q1_minus] {
        let s1 = libm::sin(q1);
        let c1 = libm::cos(q1);
        // Radial reach of the wrist centre in the arm plane.
        let rho = c1 * w_x + s1 * w_y;
        // Columns of R in the q1-rotated frame (x along rho, y across the arm plane).
        let a0 = c1 * r_00 + s1 * r_10;
        let a1 = c1 * r_01 + s1 * r_11;
        let a2 = c1 * r_02 + s1 * r_12;
        let m12 = -s1 * r_02 + c1 * r_12;

        for q3 in [q3_plus, q3_minus] {
            let s3 = libm::sin(q3);
            let c3 = libm::cos(q3);
            // SP1 for q2 (shoulder pitch): closed-form atan2.
            let l = A3 * c3 + A2;
            let q2 = libm::atan2(rho * l - A3 * s3 * h, A3 * s3 * rho + l * h);

            let q23 = q2 + q3;
            let s23 = libm::sin(q23);
            let c23 = libm::cos(q23);
            // M = (Rz(q1) Ry(q2 + q3))^T R; the wrist is Rz(q4) Ry(q5) Rz(q6).
            let m02 = c23 * a2 - s23 * r_22;
            let m20 = s23 * a0 + c23 * r_20;
            let m21 = s23 * a1 + c23 * r_21;
            let m22 = s23 * a2 + c23 * r_22;

            // SP4 for q5 (wrist pitch): R = 1, phi = 0.
            let (q5_plus, q5_minus) = sp4_pair(1.0, m22, 0.0, &policy);
            for q5 in [q5_plus, q5_minus] {
                let s5 = libm::sin(q5);
                // SP1 for q4 / q6 (wrist rolls). The s5 factors are kept as in the
                // artifact: at s5 = 0 they give atan2(+-0, +-0), as Python does.
                let q4 = libm::atan2(m12 * s5, m02 * s5);
                let q6 = libm::atan2(m21 * s5, -(m20 * s5));
                if count < MAX_CANDIDATES {
                    out[count] = [q1, q2, q3, q4, q5, q6];
                    count += 1;
                }
            }
        }
    }
    count
}

// ---------------------------------------------------------------------------
// Forward kinematics (for FK closure verification)
// ---------------------------------------------------------------------------

/// Forward kinematics — mirrors `a0509_ik.fk`: pose of `flange` in `base_link`.
///
/// Delegates to the SymPy-generated, branch-free FK in
/// [`super::generated_dynamics::fk`] (regenerate with `codegen/generate_dynamics.py`).
pub fn fk(q: &[f64; 6]) -> SMatrix<f64, 4, 4> {
    let acc = super::generated_dynamics::fk(q);
    let mut out = SMatrix::<f64, 4, 4>::zeros();
    for i in 0..4 {
        for j in 0..4 {
            out[(i, j)] = acc[i][j];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use dexhal::math::closed_form::refine6;
    use dexhal::math::kinematics::mat4_frob_diff;
    use dexhal::math::postprocess::wrap_distance;
    use dexhal::math::single::within_max_joint_step;
    use dexhal::math::{ArmModel, IkKind};
    use std::vec::Vec;

    fn tf_from_row_major(a: &[f64; 16]) -> SMatrix<f64, 4, 4> {
        let mut m = SMatrix::<f64, 4, 4>::zeros();
        for i in 0..4 {
            for j in 0..4 {
                m[(i, j)] = a[i * 4 + j];
            }
        }
        m
    }

    /// Joint vectors equal modulo 2*pi within `tol`.
    fn q_eq_mod(a: &[f64; 6], b: &[f64; 6], tol: f64) -> bool {
        (0..6).all(|i| libm::fabs(libm::remainder(a[i] - b[i], 2.0 * PI)) <= tol)
    }

    /// A generic (non-singular) configuration. q = 0 is singular three ways for the
    /// A0509 (wrist centre on the joint 1 axis, elbow straight, q5 = 0).
    const REF_Q: [f64; 6] = [0.3, -0.7, 1.2, -0.5, 0.8, 0.2];

    #[test]
    fn refine6_recovers_a_perturbed_configuration() {
        let q_true = [0.4, -1.1, 0.9, -1.3, 0.7, 0.2];
        let target = fk(&q_true);
        let seed = [0.45, -1.05, 0.85, -1.35, 0.65, 0.25];
        let q = refine6::<A0509, MAX_SOLUTIONS>(&seed, &target, 30, TolerancePolicy::DEFAULT.subproblem_numerical)
            .expect("refine6 should converge from a nearby seed");
        assert!(mat4_frob_diff(&fk(&q), &target) <= TolerancePolicy::DEFAULT.subproblem_numerical);
    }

    #[test]
    fn flange_one_near_matches_first_seeded_solution() {
        let policy = TolerancePolicy::DEFAULT;
        let configs = [REF_Q, [0.4, -1.1, 0.9, -1.3, 0.7, 0.2], [-0.7, 0.6, 1.8, 0.4, -1.2, 1.0]];
        let offsets = [-0.4, -0.1, 0.05, 0.3];
        for q_true in configs {
            let t = fk(&q_true);
            for off in offsets {
                let seed = [
                    q_true[0] + off,
                    q_true[1] - off,
                    q_true[2] + off,
                    q_true[3] - off,
                    q_true[4] + off,
                    q_true[5] - off,
                ];
                let single = A0509::flange_one(&t, &seed, IkKind::Near, policy, 15);
                let full = solve(&t, None, Some(&seed), true, true, policy, 15);
                let full = full.iter().flatten().find(|b| within_max_joint_step(b, &seed)).copied();
                match (single, full) {
                    (Some(a), Some(b)) => assert!(q_eq_mod(&a, &b, 1e-9), "single {a:?} != full {b:?}"),
                    (None, None) => {}
                    _ => panic!("single/full disagree on existence: {single:?} vs {full:?}"),
                }
            }
        }
    }

    #[test]
    fn fk_home_pose() {
        // q = 0: the arm points straight up, flange z up, at D1 + A2 + A3 + D6 = 1.056 m.
        let t = fk(&[0.0; 6]);
        let t_home = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, D1 + A2 + A3 + D6, //
            0.0, 0.0, 0.0, 1.0,
        ];
        for i in 0..4 {
            for j in 0..4 {
                let (got, expected) = (t[(i, j)], t_home[i * 4 + j]);
                assert!((got - expected).abs() < 1e-12, "fk home ({i},{j}): got {got}, expected {expected}");
            }
        }
    }

    #[test]
    fn reference_pose_round_trips_with_eight_solutions() {
        let tf = fk(&REF_Q);
        let sols = solve(&tf, None, None, false, false, TolerancePolicy::DEFAULT, 15);
        let all: Vec<[f64; 6]> = sols.iter().flatten().copied().collect();
        assert_eq!(all.len(), 8, "a generic pose has 8 solutions");
        assert!(all.iter().any(|s| q_eq_mod(s, &REF_Q, 1e-9)), "reference configuration not recovered");
    }

    #[test]
    fn matches_ssik_reference_dataset() {
        assert!(!crate::datasets::ssik_version(TEST_DATA).is_empty());
        let tol = 1e-5;
        let mut total_expected = 0usize;
        for (case_idx, (tf_arr, expected, _)) in crate::datasets::ik_cases::<6>(TEST_DATA).iter().enumerate() {
            let tf = tf_from_row_major(tf_arr);
            let sols = solve(&tf, None, None, false, false, TolerancePolicy::DEFAULT, 15);
            let got: Vec<[f64; 6]> = sols.iter().flatten().copied().collect();
            assert_eq!(got.len(), expected.len(), "case {case_idx}: solution count {} != {}", got.len(), expected.len());
            for exp in expected.iter() {
                assert!(got.iter().any(|g| q_eq_mod(g, exp, tol)), "case {case_idx}: {exp:?} not reproduced");
                total_expected += 1;
            }
        }
        assert!(total_expected > 0, "no expected solutions in dataset");
    }

    #[test]
    fn respect_limits_drops_out_of_range() {
        // Elbow beyond its +-2.7925 rad range: the geometric solution exists, the limited one does not.
        let q = [0.3, -0.7, 2.9, -0.5, 0.8, 0.2];
        let tf = fk(&q);
        let raw = solve(&tf, None, None, false, false, TolerancePolicy::DEFAULT, 15);
        assert!(raw.iter().flatten().any(|s| q_eq_mod(s, &q, 1e-9)));
        let lim = solve(&tf, None, None, true, false, TolerancePolicy::DEFAULT, 15);
        assert!(!lim.iter().flatten().any(|s| q_eq_mod(s, &q, 1e-6)), "out-of-range elbow survived");
        assert!(lim.iter().flatten().all(|s| libm::fabs(s[2]) <= 2.7925));
        // REF_Q is inside every limit and survives.
        let lim = solve(&fk(&REF_Q), None, None, true, false, TolerancePolicy::DEFAULT, 15);
        assert!(lim.iter().flatten().any(|s| q_eq_mod(s, &REF_Q, 1e-9)));
    }

    #[test]
    fn max_solutions_cap() {
        let tf = fk(&REF_Q);
        let capped = solve(&tf, Some(1), None, false, false, TolerancePolicy::DEFAULT, 15);
        assert_eq!(capped.iter().flatten().count(), 1);
    }

    #[test]
    fn q_seed_sorts_nearest_first() {
        let tf = fk(&REF_Q);
        let zero = [0.0f64; 6];
        let sols = solve(&tf, None, Some(&zero), false, false, TolerancePolicy::DEFAULT, 15);
        let solutions: Vec<[f64; 6]> = sols.iter().flatten().copied().collect();
        let d0 = wrap_distance(&solutions[0], &zero);
        assert!(solutions[1..].iter().all(|s| d0 <= wrap_distance(s, &zero) + 1e-12));
    }

    /// Singular poses: wrist (q5 = 0, joints 4 and 6 coaxial), elbow (q3 = 0 or the
    /// reach limit) and shoulder (wrist centre on the joint 1 axis). Only some joint
    /// combinations are defined there, so the original angles need not come back,
    /// but every returned solution must be finite and reproduce the pose.
    #[test]
    fn singular_poses_still_solve() {
        let cases: [([f64; 6], f64); 5] = [
            ([0.3, -0.7, 1.2, -0.5, 0.0, 0.2], 1e-8), // wrist
            ([0.3, -0.7, 1.2, -0.5, 1e-9, 0.2], 1e-8),
            ([0.3, -0.7, 0.0, -0.5, 0.8, 0.2], 1e-8), // elbow straight
            ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-8),   // all three at once (home)
            ([0.3, 0.4, -0.8, 0.0, 0.4, 0.2], 1e-8),  // wrist centre on the joint 1 axis
        ];
        for (q, tol) in cases {
            let tf = fk(&q);
            let sols = solve(&tf, None, None, false, true, TolerancePolicy::DEFAULT, 15);
            let all: Vec<[f64; 6]> = sols.iter().flatten().copied().collect();
            assert!(!all.is_empty(), "{q:?}: no solution");
            for s in &all {
                assert!(s.iter().all(|x| x.is_finite()), "{q:?}: non-finite solution {s:?}");
                let t2 = fk(s);
                for i in 0..3 {
                    for j in 0..4 {
                        assert!((t2[(i, j)] - tf[(i, j)]).abs() < tol, "{q:?}: {s:?} misses the pose at ({i},{j})");
                    }
                }
            }
        }
    }

    #[test]
    fn unreachable_target_returns_nothing() {
        let mut tf = fk(&REF_Q);
        tf[(0, 3)] = 2.0; // reach is about 0.9 m
        let sols = solve(&tf, None, None, false, false, TolerancePolicy::DEFAULT, 15);
        assert_eq!(sols.iter().flatten().count(), 0);
    }
}
