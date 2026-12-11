//! Five-joint **SO-ARM101** kinematics, dynamics and inverse kinematics.
//!
//! The SO-ARM101 arm has five actuated joints (shoulder pan, shoulder lift,
//! elbow flex, wrist flex, wrist roll); the gripper jaw is a separate actuator.
//!
//! * [`fk`], [`jacobian`] and the dynamics are the generated five-joint kernels in
//!   [`generated_dynamics`](super::generated_dynamics), derived symbolically from `so101.urdf` by
//!   `codegen/generate_dynamics.py` (the chain comes from `codegen/make_chain.py`). Nothing here
//!   is derived from a six-joint model.
//! * There is no closed-form IK generator for a five-joint arm (ssik handles 6R and 7R chains), so
//!   [`solve`] is numeric: each of a few starting configurations is polished with a bounded
//!   Levenberg-Marquardt fit (analytic Jacobian), and the fits whose FK closes within
//!   `policy.subproblem_numerical` are the solutions. The starts are *aimed* at the target from an
//!   approximate model of the arm's geometry (see [`aimed_starts`]): the arm is a pan joint, a planar
//!   three-link chain and a roll, so a pose is reached with the elbow up or down, and each aimed
//!   start lands within about a centimetre of one of those. That closure *is* the reachability test: a
//!   pose the arm cannot reach does not close from any start. Like every other arm, the strictness is
//!   the tolerance policy's: the default (`1e-5`) accepts exact poses, and a caller that can live
//!   with millimetres passes a looser `subproblem_numerical`. Unlike a closed form it cannot *prove*
//!   it found every branch; the tests compare it with a brute-force search from many random starts.
//! * [`solve_nearest`] is the nearest-reachable counterpart. The 5R arm cannot
//!   reach arbitrary SE(3) poses (a target from a camera or a teleop device is
//!   almost never exactly reachable), so it returns the closest reachable
//!   configuration together with its position and orientation error, and the
//!   caller decides whether that is close enough. It is a separate function on
//!   purpose: `ArmModel::flange_all` / `flange_one` promise solutions that close, and the
//!   exact functions here ([`solve`], [`solve_one`]) keep that promise.
//!
//! Like the rest of the crate this is `#![no_std]`, allocation-free, and every
//! loop has a hard iteration ceiling.

use core::f64::consts::PI;

use dexhal::math::kinematics::{lm_refine_masked_analytic, residual_columns};
use dexhal::math::model::IkKind;
use dexhal::math::ssik_core::wrap_to_pi;
use dexhal::math::{JointLimit, Pose, TolerancePolicy};

use super::generated_dynamics as dynx;

#[cfg(test)]
extern crate std;

#[cfg(test)]
#[path = "reference_data.rs"]
mod reference_data;

/// Number of real (actuated, non-gripper) joints.
pub const DOF: usize = 5;

/// Capacity of the IK solution array.
pub const MAX_SOLUTIONS: usize = 16;

/// Base link of the kinematic chain.
pub const BASE_LINK: &str = "base_link";

/// End-effector link (`gripper_frame_link`).
pub const EE_LINK: &str = "gripper_frame_link";

/// URDF names of the actuated joints, base to flange.
pub const JOINT_NAMES: [&str; DOF] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
];

/// Default weight of orientation against position in [`solve_nearest`]'s
/// least-squares metric: the rotation-matrix entries of the pose error are
/// multiplied by it, so `0.1` makes 1 rad of orientation error cost about as
/// much as 14 cm of position error, the right order for a 40 cm arm.
pub const DEFAULT_ROT_WEIGHT: f64 = 0.1;

/// Iteration ceiling per starting point that [`solve_nearest`]'s callers use by default. A
/// least-squares fit to a target that is *not* reachable needs more steps than polishing an
/// exact solution.
pub const NEAREST_MAX_ITERS: usize = 60;

/// Joint limits `(lo, hi)` in radians of the five real joints, from the
/// SO-101 URDF (`so101.urdf`).
pub const JOINT_LIMITS: [JointLimit; DOF] = [
    Some((-1.91986, 1.91986)),
    Some((-1.74533, 1.74533)),
    Some((-1.69, 1.69)),
    Some((-1.65806, 1.65806)),
    Some((-2.74385, 2.84121)),
];

/// All five joints are free in every fit.
const FREE: [usize; 5] = [0, 1, 2, 3, 4];

const TWO_PI: f64 = 2.0 * PI;

// ---------------------------------------------------------------------------
// Kinematics
// ---------------------------------------------------------------------------

/// Forward kinematics: pose of `gripper_frame_link` in `base_link`.
pub fn fk(q: &[f64; 5]) -> Pose {
    let t = dynx::fk(q);
    Pose::from_fn(|r, c| t[r][c])
}

/// Geometric Jacobian `[Jv; Jw]` (6 x 5) of the end-effector frame.
pub fn jacobian(q: &[f64; 5]) -> [[f64; 5]; 6] {
    dynx::jacobian(q)
}

// ---------------------------------------------------------------------------
// Dynamics
// ---------------------------------------------------------------------------

/// Gravity holding torque for a base-frame gravity vector `g`.
pub fn gravity(q: &[f64; 5], g: &[f64; 3]) -> [f64; 5] {
    dynx::gravity(q, g)
}

/// Joint-space inertia matrix `M(q)` (5 x 5).
pub fn mass_matrix(q: &[f64; 5]) -> [[f64; 5]; 5] {
    dynx::mass_matrix(q)
}

/// Velocity-product torque `C(q, qd) qd`.
pub fn coriolis(q: &[f64; 5], qd: &[f64; 5]) -> [f64; 5] {
    dynx::coriolis(q, qd)
}

/// Feed-forward torque `M qdd + C qd + g`.
pub fn inverse_dynamics(q: &[f64; 5], qd: &[f64; 5], qdd: &[f64; 5], g: &[f64; 3]) -> [f64; 5] {
    dynx::inverse_dynamics(q, qd, qdd, g)
}

// ---------------------------------------------------------------------------
// Inverse kinematics
// ---------------------------------------------------------------------------

/// 12-vector pose residual `[vec(R(q) - R_t); t(q) - t_t]`.
fn pose_residual12(q: &[f64; 5], target: &Pose) -> [f64; 12] {
    let tf = fk(q);
    let mut r = [0.0f64; 12];
    let mut k = 0usize;
    for i in 0..3 {
        for j in 0..3 {
            r[k] = tf[(i, j)] - target[(i, j)];
            k += 1;
        }
    }
    for i in 0..3 {
        r[9 + i] = tf[(i, 3)] - target[(i, 3)];
    }
    r
}

/// Analytic residual columns `d residual / d q_j`.
fn residual_jacobian(q: &[f64; 5]) -> [[f64; 12]; 5] {
    let tf = fk(q);
    let rot = [
        [tf[(0, 0)], tf[(0, 1)], tf[(0, 2)]],
        [tf[(1, 0)], tf[(1, 1)], tf[(1, 2)]],
        [tf[(2, 0)], tf[(2, 1)], tf[(2, 2)]],
    ];
    residual_columns(&rot, &dynx::jacobian(q))
}

fn frob_residual(q: &[f64; 5], target: &Pose) -> f64 {
    let tf = fk(q);
    let mut s = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            let d = tf[(i, j)] - target[(i, j)];
            s += d * d;
        }
    }
    libm::sqrt(s)
}

fn q_close_wrap(a: &[f64; 5], b: &[f64; 5], tol: f64) -> bool {
    for i in 0..5 {
        if libm::fabs(wrap_to_pi(a[i] - b[i])) > tol {
            return false;
        }
    }
    true
}

/// Every joint wrapped into `(-pi, pi]`. A fit is free to wander by whole turns (FK is `2*pi`
/// periodic), so a correct solution can come back several turns away from the one in the limits.
fn wrap_all(q: &[f64; 5]) -> [f64; 5] {
    let mut out = *q;
    for v in out.iter_mut() {
        *v = wrap_to_pi(*v);
    }
    out
}

fn limits(i: usize) -> (f64, f64) {
    JOINT_LIMITS[i].unwrap_or((f64::NEG_INFINITY, f64::INFINITY))
}

fn wrap_to_limits(q: &[f64; 5]) -> [f64; 5] {
    let mut out = *q;
    for (i, v) in out.iter_mut().enumerate() {
        let (lo, hi) = limits(i);
        if *v < lo {
            let w = *v + TWO_PI;
            if w <= hi {
                *v = w;
            }
        } else if *v > hi {
            let w = *v - TWO_PI;
            if w >= lo {
                *v = w;
            }
        }
    }
    out
}

/// Each joint moved to the nearest value inside its limits.
fn clamp_to_limits(q: &[f64; 5]) -> [f64; 5] {
    let mut out = *q;
    for (i, v) in out.iter_mut().enumerate() {
        let (lo, hi) = limits(i);
        *v = v.clamp(lo, hi);
    }
    out
}

fn in_limits(q: &[f64; 5]) -> bool {
    for (i, v) in q.iter().enumerate() {
        let (lo, hi) = limits(i);
        if *v < lo || *v > hi {
            return false;
        }
    }
    true
}

fn seed_dist(q: &[f64; 5], seed: &[f64; 5]) -> f64 {
    let mut s = 0.0;
    for i in 0..5 {
        let d = wrap_to_pi(q[i] - seed[i]);
        s += d * d;
    }
    s
}

/// Lower bound on the LM iterations per start in [`solve`]. A fit from an aimed start needs more
/// steps than the polish of a closed-form candidate that `refinement_max_iters` was sized for.
pub const MULTISTART_MIN_ITERS: usize = 50;

/// Number of spread starting configurations [`solve_nearest`] tries, after the aimed ones (besides
/// `q_seed`), unless an earlier fit is already exact.
pub const FALLBACK_STARTS: usize = 8;

/// A fit whose weighted error is at or below this counts as exact (no further starts are tried).
const EXACT_SCORE: f64 = 1.0e-6;

/// Roberts' R5 low-discrepancy sequence: `alpha_j = frac(phi^-(j+1))` with `phi` the positive
/// root of `x^6 = x + 1`, giving well-spread points in five dimensions for any count.
const R5_ALPHA: [f64; 5] = [
    0.8812714616335696,
    0.7766393890897683,
    0.6844301295853427,
    0.6031687406857283,
    0.5315553977157914,
];

// Geometry of the arm at q = 0 (metres, base frame; the joint origins of `so101.urdf`). These only
// aim the starting points of the fits below, so a rounding error here costs iterations, not
// correctness; `aimed_starts_are_close_to_a_solution` checks them against the generated FK.
//
// At q = 0 the pan axis is -z through (PAN_X, 0), and shoulder_lift, elbow_flex and wrist_flex are
// parallel (+y) axes in one vertical plane, so the arm is a pan joint, a planar three-link chain
// and a roll about the tool's z axis (which points along +x at q = 0).
const PAN_X: f64 = 0.0388353;
/// shoulder_lift axis point, `(x, z)`.
const J1: [f64; 2] = [0.0692345, 0.1166];
/// shoulder_lift -> elbow_flex and elbow_flex -> wrist_flex, `(x, z)`.
const U1: [f64; 2] = [0.028, 0.11257];
const U2: [f64; 2] = [0.1349, 0.0052];
/// wrist_flex axis point to the flange (`gripper_frame_link`), `(x, z)`.
const WRIST_TO_TOOL: [f64; 2] = [0.1592274, -0.0079013];

/// `(x, z)` rotated as `Ry(theta)` rotates it.
fn ry_xz(theta: f64, v: [f64; 2]) -> [f64; 2] {
    let (s, c) = (libm::sin(theta), libm::cos(theta));
    [v[0] * c + v[1] * s, -v[0] * s + v[1] * c]
}

fn ang_xz(v: [f64; 2]) -> f64 {
    libm::atan2(v[1], v[0])
}

/// The shoulder pan that points the arm at the target: the azimuth of the target about the pan
/// axis, negated (the pan axis is -z). Exact for a tool on the arm's plane, which the flange is to
/// within a few millimetres; ill-defined for a target on the pan axis.
fn pan_aim(t: &Pose) -> f64 {
    wrap_to_pi(-libm::atan2(t[(1, 3)], t[(0, 3)] - PAN_X))
}

/// Capacity of the aimed-start array: four pan candidates times two elbow branches.
const AIMED_MAX: usize = 8;

/// Least angle (rad) between the elbow-up and elbow-down starts around the straight (or folded) elbow.
const MIN_ELBOW_SPLIT: f64 = 0.25;

/// A target within this distance (m) of the pan axis gets starts from the tool's orientation too:
/// its position says little about the pan there.
const NEAR_AXIS: f64 = 0.10;

/// The shoulder pan implied by the tool's orientation: the tool's z axis lies in the arm's vertical
/// plane, so its horizontal direction gives the pan (up to the half turn `aimed_starts` also tries).
/// Well-defined unless the tool points straight up or down, which is exactly where the position
/// gives the pan best.
fn pan_from_tool_axis(t: &Pose) -> f64 {
    wrap_to_pi(-libm::atan2(t[(1, 2)], t[(0, 2)]))
}

/// Starting configurations aimed at the target, and how many there are.
///
/// For each pan that points the arm's plane at the target (`pan_aim` and the opposite, with the arm
/// reaching back over itself; for a target near the pan axis also the two the tool's orientation
/// gives), the elbow-up and the elbow-down solution of an approximate model of the arm. A reachable
/// pose is typically exactly reachable in two of these (the ones that share its pan and roll),
/// because the tool sits a few millimetres off the roll axis.
///
/// The pitch sum `sigma = lift + elbow + wrist_flex` follows from where the tool's z axis points, and
/// the roll from the rotation left over. That fixes the wrist point, and lift and elbow are the two
/// solutions of a planar two-link problem (law of cosines, with the reach clamped for a target out of
/// range). The model neglects the tool's offset from the roll axis, so the starts are close to a
/// solution rather than on it.
fn aimed_starts(t: &Pose) -> ([[f64; 5]; AIMED_MAX], usize) {
    let mut out = [[0.0f64; 5]; AIMED_MAX];
    let mut n = 0usize;
    let p1 = pan_aim(t);
    let near_axis = libm::hypot(t[(0, 3)] - PAN_X, t[(1, 3)]) < NEAR_AXIS;
    let p2 = pan_from_tool_axis(t);
    let pans = [p1, wrap_to_pi(p1 + PI), p2, wrap_to_pi(p2 + PI)];
    for pan in pans.iter().take(if near_axis { 4 } else { 2 }) {
        let two = aimed_for_pan(t, *pan);
        out[n] = two[0];
        out[n + 1] = two[1];
        n += 2;
    }
    (out, n)
}

/// The elbow-up and elbow-down starts for a given pan (see [`aimed_starts`]).
fn aimed_for_pan(t: &Pose, q0: f64) -> [[f64; 5]; 2] {
    let (s0, c0) = (libm::sin(q0), libm::cos(q0));

    // Pitch sum: the tool z axis un-panned lies in the arm's x-z plane, rotated by sigma from +x.
    let w = [c0 * t[(0, 2)] - s0 * t[(1, 2)], t[(2, 2)]];
    let sigma = libm::atan2(-w[1], w[0]);

    // Roll: what is left of the orientation, a rotation about the tool z axis (the joint axis is -z).
    let known = fk(&[q0, sigma, 0.0, 0.0, 0.0]);
    let (mut rd00, mut rd10) = (0.0, 0.0);
    for k in 0..3 {
        rd00 += known[(k, 0)] * t[(k, 0)];
        rd10 += known[(k, 1)] * t[(k, 0)];
    }
    let q4 = -libm::atan2(rd10, rd00);

    // Wrist point in the arm's plane (un-pan the target, step back along the tool).
    let (dx, dy) = (t[(0, 3)] - PAN_X, t[(1, 3)]);
    let tool = [PAN_X + c0 * dx - s0 * dy, t[(2, 3)]];
    let off = ry_xz(sigma, WRIST_TO_TOOL);
    let d = [tool[0] - off[0] - J1[0], tool[1] - off[1] - J1[1]];

    // Planar two-link solve for elbow (q2) and lift (q1).
    let (l1sq, l2sq) = (U1[0] * U1[0] + U1[1] * U1[1], U2[0] * U2[0] + U2[1] * U2[1]);
    let c = ((d[0] * d[0] + d[1] * d[1] - l1sq - l2sq) / (2.0 * libm::sqrt(l1sq * l2sq)))
        .clamp(-1.0, 1.0);
    // Keep the two elbow starts apart: with the elbow nearly straight (or folded) the two solutions
    // nearly coincide, and starts on top of each other would both fall into the same one.
    let phi = libm::acos(c).clamp(MIN_ELBOW_SPLIT, PI - MIN_ELBOW_SPLIT);
    let delta = ang_xz(U2) - ang_xz(U1);
    let mut out = [[0.0f64; 5]; 2];
    for (k, o) in out.iter_mut().enumerate() {
        let sgn = if k == 0 { 1.0 } else { -1.0 };
        let q2 = delta - sgn * phi;
        let u2 = ry_xz(q2, U2);
        let w2 = [U1[0] + u2[0], U1[1] + u2[1]];
        let q1 = ang_xz(w2) - ang_xz(d);
        let q3 = sigma - q1 - q2;
        *o = [q0, wrap_to_pi(q1), wrap_to_pi(q2), wrap_to_pi(q3), q4];
    }
    out
}

/// The `k`-th spread starting configuration for a target whose pan is `pan`: the other four joints
/// are a deterministic low-discrepancy point over their limits. These are the safety net behind
/// [`aimed_starts`] for targets where the aiming is poor (a target near the pan axis, say).
fn spread_start(k: usize, pan: f64) -> [f64; 5] {
    let mut q = [0.0f64; 5];
    for (i, v) in q.iter_mut().enumerate() {
        let (lo, hi) = limits(i);
        let u = (0.5 + (k as f64 + 1.0) * R5_ALPHA[i]) % 1.0;
        *v = lo + u * (hi - lo);
    }
    q[0] = pan;
    q
}

/// Inverse kinematics for the five real joints.
///
/// * `t` - 4x4 target pose of `gripper_frame_link` in `base_link`.
/// * `max_solutions` - cap on returned solutions (after dedup and limits).
/// * `q_seed` - when `Some`, it is also a starting point, and solutions are sorted nearest-first
///   (wrap-to-pi).
/// * `respect_limits` - drop solutions outside [`JOINT_LIMITS`] (after a
///   `+-2*pi` wrap-into-limits attempt).
/// * `policy` - FK closure (`subproblem_numerical`) and dedup tolerances.
/// * `refinement_max_iters` - LM iterations per start, raised to [`MULTISTART_MIN_ITERS`].
///
/// Returns every distinct solution whose FK closes to `policy.subproblem_numerical`
/// (Frobenius norm of the 4x4 difference, so about metres of position error and
/// radians of orientation error); poses outside that tolerance of the arm's
/// reachable set return all-`None`. Use [`solve_nearest`] to get the closest
/// reachable configuration instead.
pub fn solve(
    t: &Pose,
    max_solutions: Option<usize>,
    q_seed: Option<&[f64; 5]>,
    respect_limits: bool,
    policy: TolerancePolicy,
    refinement_max_iters: usize,
) -> [Option<[f64; 5]>; MAX_SOLUTIONS] {
    let fk_atol = policy.subproblem_numerical;
    let dedup_atol = policy.subproblem_dedup;
    let iters = refinement_max_iters.max(MULTISTART_MIN_ITERS);
    let (aimed, n_aimed) = aimed_starts(t);

    let mut out: [Option<[f64; 5]>; MAX_SOLUTIONS] = [None; MAX_SOLUTIONS];
    let mut count = 0usize;
    let mut out_res = [f64::INFINITY; MAX_SOLUTIONS];

    let n_seed = q_seed.is_some() as usize;
    for k in 0..n_seed + n_aimed {
        let start = match q_seed {
            Some(seed) if k == 0 => *seed,
            _ => aimed[k - n_seed],
        };
        let refined = lm_refine_masked_analytic::<5, 5, _, _>(
            &start,
            &FREE,
            |q| pose_residual12(q, t),
            residual_jacobian,
            iters,
        );
        if !refined.iter().all(|v| v.is_finite()) {
            continue;
        }
        let residual = frob_residual(&refined, t);
        // The refinement minimises the 12-vector residual, which does not read the target's bottom
        // row, but this Frobenius residual does: a NaN there (or anywhere) makes it NaN, and
        // `NaN > fk_atol` is false, so a comparison alone would accept the candidate.
        if !residual.is_finite() || residual > fk_atol {
            continue;
        }
        let q5 = wrap_all(&refined);

        // De-duplicate modulo 2*pi, keeping the lowest residual (as the ssik reference does).
        let mut dup = None;
        for (j, slot) in out.iter().take(count).enumerate() {
            if let Some(existing) = slot {
                if q_close_wrap(&q5, existing, dedup_atol) {
                    dup = Some(j);
                    break;
                }
            }
        }
        match dup {
            Some(j) => {
                if residual < out_res[j] {
                    out[j] = Some(q5);
                    out_res[j] = residual;
                }
            }
            None if count < MAX_SOLUTIONS => {
                out[count] = Some(q5);
                out_res[count] = residual;
                count += 1;
            }
            None => {}
        }
    }

    if respect_limits {
        let mut filtered: [Option<[f64; 5]>; MAX_SOLUTIONS] = [None; MAX_SOLUTIONS];
        let mut n = 0usize;
        for s in out.iter().take(count).flatten() {
            let q = wrap_to_limits(s);
            if in_limits(&q) && n < MAX_SOLUTIONS {
                filtered[n] = Some(q);
                n += 1;
            }
        }
        out = filtered;
        count = n;
    }

    if let Some(seed) = q_seed {
        for i in 1..count {
            let mut j = i;
            while j > 0 {
                let prev = out[j - 1].unwrap();
                let curr = out[j].unwrap();
                if seed_dist(&prev, seed) > seed_dist(&curr, seed) {
                    out.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
    }

    if let Some(max) = max_solutions {
        let cap = max.min(count);
        for slot in out.iter_mut().take(count).skip(cap) {
            *slot = None;
        }
    }

    out
}

/// One exact solution inside the joint limits, for `ArmModel::flange_one`.
///
/// * [`IkKind::Fast`]: polish `q_seed` alone first, and return that root when its FK closes to
///   `policy.subproblem_numerical` and it lies in the limits (about 2 us from a good seed, the servo
///   loop's case). Otherwise fall back to [`IkKind::Near`].
/// * [`IkKind::Near`]: [`solve`] (the seed and the aimed starts, limits respected) and its
///   nearest-to-seed entry.
///
/// `None` when the target is not reachable to the policy's tolerance or no solution lies inside the
/// limits. The caller (`Arm::ik_one`) maps each joint to the turn nearest the seed and applies the
/// continuity bound, so this does not.
pub fn solve_one(
    t: &Pose,
    q_seed: &[f64; 5],
    kind: IkKind,
    policy: TolerancePolicy,
    refinement_max_iters: usize,
) -> Option<[f64; 5]> {
    if kind == IkKind::Fast {
        let refined = lm_refine_masked_analytic::<5, 5, _, _>(
            q_seed,
            &FREE,
            |q| pose_residual12(q, t),
            residual_jacobian,
            refinement_max_iters.max(MULTISTART_MIN_ITERS),
        );
        if refined.iter().all(|v| v.is_finite()) && frob_residual(&refined, t) <= policy.subproblem_numerical {
            let q = wrap_to_limits(&wrap_all(&refined));
            if in_limits(&q) {
                return Some(q);
            }
        }
    }
    solve(t, Some(1), Some(q_seed), true, policy, refinement_max_iters)[0]
}

/// The closest reachable configuration to a target, and how far it falls short.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    /// The five joint angles.
    pub q: [f64; 5],
    /// Distance between the reached and the target position, in metres.
    pub position_error: f64,
    /// Angle of the rotation between the reached and the target orientation, in radians.
    pub orientation_error: f64,
}

/// Pose residual with the rotation-matrix entries scaled by `w` (see [`DEFAULT_ROT_WEIGHT`]).
fn weighted_residual12(q: &[f64; 5], target: &Pose, w: f64) -> [f64; 12] {
    let mut r = pose_residual12(q, target);
    for v in r.iter_mut().take(9) {
        *v *= w;
    }
    r
}

/// Analytic columns of [`weighted_residual12`].
fn weighted_residual_jacobian(q: &[f64; 5], w: f64) -> [[f64; 12]; 5] {
    let mut cols = residual_jacobian(q);
    for col in cols.iter_mut() {
        for v in col.iter_mut().take(9) {
            *v *= w;
        }
    }
    cols
}

fn norm12(r: &[f64; 12]) -> f64 {
    let mut s = 0.0;
    for v in r {
        s += v * v;
    }
    libm::sqrt(s)
}

/// `(position error in m, orientation error in rad)` of `q` against `target`.
fn pose_errors(q: &[f64; 5], target: &Pose) -> (f64, f64) {
    let tf = fk(q);
    let mut dp = 0.0;
    for i in 0..3 {
        let d = tf[(i, 3)] - target[(i, 3)];
        dp += d * d;
    }
    // trace(R^T R_target) = 1 + 2 cos(angle)
    let mut tr = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            tr += tf[(i, j)] * target[(i, j)];
        }
    }
    let c = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    (libm::sqrt(dp), libm::acos(c))
}

/// The reachable configuration closest to `t`, for targets that are *not* exactly reachable.
///
/// A five-joint arm reaches a 5-D subset of SE(3), and a target from a camera, a teleop device
/// or a hand-typed pose is almost never in it. This minimises the weighted pose error
/// `|p(q) - p_t|^2 + rot_weight^2 |R(q) - R_t|_F^2` over the five joints and returns the
/// minimiser with its position and orientation error, so the caller decides whether it is close
/// enough. (`rot_weight` is in metres per unit of rotation-matrix error; see
/// [`DEFAULT_ROT_WEIGHT`].)
///
/// Every start is polished with the same bounded, analytic-Jacobian Levenberg-Marquardt step as
/// [`solve`]: `q_seed` when given, then, unless the seed's fit is already exact,
/// [`FALLBACK_STARTS`] fixed, well-spread configurations (deterministic, with the pan pointed at
/// the target). Candidates that end at the same optimum (within `1e-6` relative) are different
/// *branches* of it; the one nearest `q_seed` wins, with each joint moved to the `2*pi` turn
/// nearest the seed when the limits allow, so a continuous target path gives a continuous joint
/// path. When the target is exactly reachable the result is the exact solution on that branch,
/// with zero error. Without a seed the first exact fit is returned.
///
/// With `respect_limits`, an optimum outside the joint limits is moved into them (wrapped by
/// `2*pi` where that helps, then clamped), and the returned errors are those of the clamped
/// configuration, so they stay honest. The fit itself is unconstrained: it does not search along a
/// limit, so near a limit the result is a good configuration, not necessarily the constrained
/// optimum.
///
/// `_policy` is accepted so the signature matches [`solve`]'s callers; the fit does not use it.
///
/// Returns `None` when the target has a non-finite entry anywhere (the fit reads only the 12 pose
/// entries, so a NaN in the bottom row would otherwise go unnoticed) or when no start produces a
/// finite optimum. A target nowhere near the arm still returns the closest configuration, with a
/// large error.
pub fn solve_nearest(
    t: &Pose,
    q_seed: Option<&[f64; 5]>,
    respect_limits: bool,
    rot_weight: f64,
    _policy: TolerancePolicy,
    max_iters: usize,
) -> Option<Nearest> {
    if !t.iter().all(|v| v.is_finite()) {
        return None;
    }
    const CAP: usize = 1 + AIMED_MAX + FALLBACK_STARTS;
    let pan = pan_aim(t);

    let mut cand_q = [[0.0f64; 5]; CAP];
    let mut cand_score = [0.0f64; CAP];
    let mut n_cand = 0usize;
    let mut best = f64::INFINITY;

    // Polish one start; record the optimum (limits applied) and its weighted score.
    let mut polish = |start: &[f64; 5], n_cand: &mut usize, best: &mut f64| {
        let refined = lm_refine_masked_analytic::<5, 5, _, _>(
            start,
            &FREE,
            |q| weighted_residual12(q, t, rot_weight),
            |q| weighted_residual_jacobian(q, rot_weight),
            max_iters,
        );
        if !refined.iter().all(|v| v.is_finite()) {
            return;
        }
        let refined = wrap_all(&refined);
        let q5 = if respect_limits {
            clamp_to_limits(&wrap_to_limits(&refined))
        } else {
            refined
        };
        let score = norm12(&weighted_residual12(&q5, t, rot_weight));
        if !score.is_finite() {
            return;
        }
        cand_q[*n_cand] = q5;
        cand_score[*n_cand] = score;
        *n_cand += 1;
        if score < *best {
            *best = score;
        }
    };

    if let Some(seed) = q_seed {
        polish(seed, &mut n_cand, &mut best);
    }
    // Unless the seed already reaches the target exactly, also try a fixed, well-spread set of
    // starting configurations (deterministic). From a distant seed a fit can settle in a poor local
    // optimum, and a different branch can be the closest one.
    if best > EXACT_SCORE {
        let (aimed, n_aimed) = aimed_starts(t);
        for start in aimed.iter().take(n_aimed) {
            polish(start, &mut n_cand, &mut best);
            if q_seed.is_none() && best <= EXACT_SCORE {
                break;
            }
        }
    }
    if best > EXACT_SCORE {
        for k in 0..FALLBACK_STARTS {
            polish(&spread_start(k, pan), &mut n_cand, &mut best);
        }
    }
    if n_cand == 0 {
        return None;
    }

    // Among the candidates at the best optimum, the one nearest the seed (the first without a seed).
    let threshold = best * (1.0 + 1e-6) + 1e-12;
    let mut pick = usize::MAX;
    for i in 0..n_cand {
        if cand_score[i] > threshold {
            continue;
        }
        let better = match q_seed {
            Some(seed) => {
                pick == usize::MAX || seed_dist(&cand_q[i], seed) < seed_dist(&cand_q[pick], seed)
            }
            None => pick == usize::MAX,
        };
        if better {
            pick = i;
        }
    }
    let mut q = cand_q[pick];
    if let Some(seed) = q_seed {
        for (i, v) in q.iter_mut().enumerate() {
            let near = seed[i] + wrap_to_pi(*v - seed[i]);
            let (lo, hi) = limits(i);
            if near >= lo && near <= hi {
                *v = near;
            }
        }
    }
    let (position_error, orientation_error) = pose_errors(&q, t);
    Some(Nearest {
        q,
        position_error,
        orientation_error,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use dexhal::math::Arm;
    use nalgebra::SMatrix;
    use std::vec::Vec;

    use super::super::arm::So101;

    const G: [f64; 3] = [0.0, 0.0, -9.81];
    const POLICY: TolerancePolicy = TolerancePolicy::DEFAULT;

    /// xorshift64* - deterministic, no external dependencies.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let v = self.0.wrapping_mul(0x2545F4914F6CDD1D);
            (v >> 11) as f64 / (1u64 << 53) as f64
        }
        /// A configuration inside the joint limits, shrunk toward the middle by `shrink`.
        fn q5(&mut self, shrink: f64) -> [f64; 5] {
            let mut q = [0.0; 5];
            for i in 0..5 {
                let (lo, hi) = limits(i);
                let mid = 0.5 * (lo + hi);
                let half = 0.5 * (hi - lo) * shrink;
                q[i] = mid + half * (2.0 * self.next() - 1.0);
            }
            q
        }
    }

    fn q_eq_mod(a: &[f64; 5], b: &[f64; 5], tol: f64) -> bool {
        (0..5).all(|i| libm::fabs(libm::remainder(a[i] - b[i], TWO_PI)) <= tol)
    }

    use reference_data as rd;

    // ---- Pinocchio ground truth: original, unmodified upstream URDF, jaw locked at 0 ----

    #[test]
    fn fk_matches_pinocchio_on_the_original_urdf() {
        let mut worst = 0.0f64;
        for i in 0..rd::N_CASES {
            let t = fk(&rd::q(i));
            let tref = rd::t(i);
            for r in 0..4 {
                for c in 0..4 {
                    worst = worst.max(libm::fabs(t[(r, c)] - tref[r * 4 + c]));
                }
            }
        }
        std::println!("max |T_dexforge - T_pinocchio(original URDF)| = {worst:.3e}");
        // Snapping the URDF's rounding noise moves FK by ~3e-6 m and ~2e-5 in rotation entries.
        assert!(
            worst < 5e-5,
            "FK deviates from Pinocchio on the original URDF: {worst}"
        );
    }

    #[test]
    fn dynamics_match_pinocchio_on_the_original_urdf() {
        let (mut wg, mut wm, mut wc, mut wt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..rd::N_CASES {
            let (q, qd, qdd) = (rd::q(i), rd::qd(i), rd::qdd(i));
            let g = gravity(&q, &G);
            let m = mass_matrix(&q);
            let c = coriolis(&q, &qd);
            let tau = inverse_dynamics(&q, &qd, &qdd, &G);
            let (gr, mr, cr, tr) = (
                rd::gravity_torque(i),
                rd::mass(i),
                rd::coriolis_torque(i),
                rd::tau(i),
            );
            for a in 0..5 {
                wg = wg.max(libm::fabs(g[a] - gr[a]));
                wc = wc.max(libm::fabs(c[a] - cr[a]));
                wt = wt.max(libm::fabs(tau[a] - tr[a]));
                for b in 0..5 {
                    wm = wm.max(libm::fabs(m[a][b] - mr[a * 5 + b]));
                }
            }
        }
        std::println!(
            "max dynamics deviation vs Pinocchio (original URDF): gravity {wg:.2e}, M {wm:.2e}, coriolis {wc:.2e}, tau {wt:.2e}"
        );
        // The jaw is folded into gripper_link and joint origins are snapped (~3 um); both are tiny.
        assert!(wg < 1e-4 && wm < 1e-4 && wc < 1e-4 && wt < 1e-4);
    }

    #[test]
    fn jacobian_linear_part_matches_finite_difference_of_fk() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let h = 1e-6;
        for _ in 0..50 {
            let q = rng.q5(0.8);
            let j = jacobian(&q);
            let t0 = fk(&q);
            for k in 0..5 {
                let mut qp = q;
                qp[k] += h;
                let t1 = fk(&qp);
                for r in 0..3 {
                    let fd = (t1[(r, 3)] - t0[(r, 3)]) / h;
                    assert!(
                        libm::fabs(fd - j[r][k]) < 1e-4,
                        "Jv[{r}][{k}]: fd {fd} vs {}",
                        j[r][k]
                    );
                }
            }
        }
    }

    // ---- IK ----

    #[test]
    fn ik_recovers_every_reachable_configuration() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut total = 0usize;
        for case in 0..300 {
            let q = rng.q5(0.9);
            let t = fk(&q);
            let sols = solve(&t, None, None, false, POLICY, 15);
            let got: Vec<[f64; 5]> = sols.iter().flatten().copied().collect();
            assert!(
                !got.is_empty(),
                "case {case}: no solutions for reachable q = {q:?}"
            );
            assert!(
                got.iter().any(|s| q_eq_mod(s, &q, 1e-5)),
                "case {case}: q = {q:?} not recovered; got {got:?}"
            );
            for s in &got {
                let res = frob_residual(s, &t);
                assert!(
                    res <= POLICY.subproblem_numerical,
                    "case {case}: residual {res}"
                );
            }
            total += got.len();
        }
        std::println!("300 reachable cases, {total} solutions in total");
    }

    #[test]
    fn ik_returns_nothing_for_unreachable_poses() {
        // Rotate the end-effector about the base y axis while holding position: an orientation
        // change the 5R arm (pan + three pitch joints + roll) cannot absorb in general.
        let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
        let n = 100;
        let mut empty = 0usize;
        for _ in 0..n {
            let q = rng.q5(0.7);
            let mut t = fk(&q);
            let a = 0.25; // rad, far above numerical slack
            let (s, c) = (libm::sin(a), libm::cos(a));
            let ry = SMatrix::<f64, 3, 3>::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
            let rn = ry * t.fixed_view::<3, 3>(0, 0).into_owned();
            for i in 0..3 {
                for j in 0..3 {
                    t[(i, j)] = rn[(i, j)];
                }
            }
            let sols = solve(&t, None, None, false, POLICY, 15);
            // Whatever is returned must genuinely close; generically nothing should.
            for s in sols.iter().flatten() {
                assert!(frob_residual(s, &t) <= POLICY.subproblem_numerical);
            }
            if sols.iter().flatten().count() == 0 {
                empty += 1;
            }
        }
        assert!(
            empty >= n - 2,
            "expected (almost) all perturbed poses unreachable, only {empty}/{n} empty"
        );
    }

    #[test]
    fn solve_one_is_exact_near_the_seed_and_nearest_when_asked() {
        let mut rng = Rng(0x5EED_0001_0203_0405);
        let mut separated_cases = 0usize;
        for case in 0..200 {
            let q = rng.q5(0.9);
            let t = fk(&q);
            // A seed a little off the target configuration, as in a servo loop.
            let mut seed = q;
            for v in seed.iter_mut() {
                *v += 0.15 * (2.0 * rng.next() - 1.0);
            }
            let all = solve(&t, None, Some(&seed), true, POLICY, 15);
            let first = all[0].expect("a reachable pose has a solution");
            for kind in [IkKind::Fast, IkKind::Near] {
                let got = solve_one(&t, &seed, kind, POLICY, 15)
                    .unwrap_or_else(|| panic!("case {case} {kind:?}: no solution for reachable q = {q:?}"));
                assert!(in_limits(&got), "case {case} {kind:?}: outside the limits");
                assert!(
                    frob_residual(&got, &t) <= POLICY.subproblem_numerical,
                    "case {case} {kind:?}: does not close"
                );
                // A root near the seed (the continuity bound is the caller's, `Arm::ik_one`).
                for i in 0..5 {
                    assert!(libm::fabs(wrap_to_pi(got[i] - seed[i])) < 0.6, "case {case} {kind:?}: joint {i} is far from the seed");
                }
            }
            // `Near` is the head of the seeded enumeration, and no further from the seed than the
            // configuration the pose came from.
            let near = solve_one(&t, &seed, IkKind::Near, POLICY, 15).unwrap();
            assert!(q_eq_mod(&near, &first, 1e-9), "case {case}: Near is not the nearest enumerated");
            assert!(seed_dist(&near, &seed) <= seed_dist(&q, &seed) + 1e-9);
            // Near a straight elbow the two elbow branches can lie closer together than the seed's
            // offset, and either is a correct answer. Where the pose's other solutions are far from
            // `q`, both kinds must return `q` itself.
            let separated = all.iter().flatten().all(|s| q_eq_mod(s, &q, 1e-4) || seed_dist(s, &q) > 1.0);
            if separated {
                separated_cases += 1;
                for kind in [IkKind::Fast, IkKind::Near] {
                    let got = solve_one(&t, &seed, kind, POLICY, 15).unwrap();
                    assert!(q_eq_mod(&got, &q, 1e-4), "case {case} {kind:?}: left the seed's branch: {got:?} vs {q:?}");
                }
            }
        }
        std::println!("{separated_cases}/200 cases had well-separated branches");
        assert!(separated_cases >= 100, "the branch-following check ran on only {separated_cases} cases");
    }

    #[test]
    fn solve_one_finds_a_solution_from_a_far_seed_and_refuses_unreachable_poses() {
        let mut rng = Rng(0x5EED_0002_1112_1314);
        for case in 0..100 {
            let q = rng.q5(0.8);
            let t = fk(&q);
            // Far from every solution of this pose: the seed polish alone may fail, so `Fast`
            // must fall back to the enumeration instead of giving up.
            let seed = rng.q5(1.0);
            for kind in [IkKind::Fast, IkKind::Near] {
                let got = solve_one(&t, &seed, kind, POLICY, 15)
                    .unwrap_or_else(|| panic!("case {case} {kind:?}: none from a far seed, q = {q:?}"));
                assert!(frob_residual(&got, &t) <= POLICY.subproblem_numerical);
                assert!(in_limits(&got));
            }
        }
        // A pose the arm cannot reach (rotate the tool 0.3 rad about the base y axis).
        let mut unreachable = 0usize;
        for _ in 0..50 {
            let q = rng.q5(0.7);
            let mut t = fk(&q);
            let (s, c) = (libm::sin(0.3), libm::cos(0.3));
            let ry = SMatrix::<f64, 3, 3>::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
            let rn = ry * t.fixed_view::<3, 3>(0, 0).into_owned();
            for i in 0..3 {
                for j in 0..3 {
                    t[(i, j)] = rn[(i, j)];
                }
            }
            let fast = solve_one(&t, &q, IkKind::Fast, POLICY, 15);
            let near = solve_one(&t, &q, IkKind::Near, POLICY, 15);
            // Whatever is returned must genuinely close; generically nothing should.
            for s in fast.iter().chain(near.iter()) {
                assert!(frob_residual(s, &t) <= POLICY.subproblem_numerical);
            }
            if fast.is_none() && near.is_none() {
                unreachable += 1;
            }
        }
        assert!(unreachable >= 48, "only {unreachable}/50 unreachable poses were refused");
    }

    #[test]
    fn respect_limits_keeps_the_in_range_solution() {
        let mut rng = Rng(0x0F0F_1234_ABCD_9876);
        for _ in 0..100 {
            let q = rng.q5(0.9);
            let t = fk(&q);
            let sols = solve(&t, None, None, true, POLICY, 15);
            for s in sols.iter().flatten() {
                assert!(in_limits(s), "returned solution outside the limits: {s:?}");
            }
            assert!(sols.iter().flatten().any(|s| q_eq_mod(s, &q, 1e-5)));
        }
    }

    #[test]
    fn seed_sorts_nearest_first_and_cap_truncates() {
        let mut rng = Rng(0xABCD_EF01_2345_6789);
        let mut saw_multi = false;
        for _ in 0..100 {
            let q = rng.q5(0.9);
            let t = fk(&q);
            let v: Vec<[f64; 5]> = solve(&t, None, Some(&q), false, POLICY, 15)
                .iter()
                .flatten()
                .copied()
                .collect();
            if v.len() > 1 {
                saw_multi = true;
                let d0 = seed_dist(&v[0], &q);
                for s in &v[1..] {
                    assert!(d0 <= seed_dist(s, &q) + 1e-12);
                }
                let one = solve(&t, Some(1), Some(&q), false, POLICY, 15);
                assert_eq!(one.iter().flatten().count(), 1);
            }
        }
        assert!(saw_multi, "no multi-solution case was exercised");
    }

    #[test]
    fn arm_facade_round_trips_with_a_tcp_offset() {
        let mut arm = Arm::<So101, DOF, MAX_SOLUTIONS>::new();
        let mut tcp = Pose::identity();
        tcp[(2, 3)] = 0.05;
        arm.set_tcp(&tcp).expect("tcp");
        let mut rng = Rng(0x5555_AAAA_5555_AAAA);
        let q = rng.q5(0.8);
        let target = arm.fk(&q);
        let sols = arm.ik_all(&target, None, false, true, POLICY, 15);
        assert!(sols.iter().flatten().any(|s| q_eq_mod(s, &q, 1e-5)));
        // The single-solution entry point, through the facade (TCP offset, continuity bound).
        let mut seed = q;
        for v in seed.iter_mut() {
            *v += 0.1;
        }
        for kind in [IkKind::Fast, IkKind::Near] {
            let one = arm.ik_one(&target, &seed, kind, POLICY).expect("ik_one");
            assert!(q_eq_mod(&one, &q, 1e-4), "{kind:?}: {one:?} vs {q:?}");
        }
    }

    // ---- leniency: tolerance policy and nearest-reachable ----

    /// `t` moved by up to `pos` metres per axis and rotated by about `ang` radians about a random axis.
    fn perturbed(rng: &mut Rng, t: &Pose, pos: f64, ang: f64) -> Pose {
        use nalgebra::{Rotation3, Vector3};
        let mut out = *t;
        for i in 0..3 {
            out[(i, 3)] += pos * (2.0 * rng.next() - 1.0);
        }
        let axis = Vector3::new(
            2.0 * rng.next() - 1.0,
            2.0 * rng.next() - 1.0,
            2.0 * rng.next() - 1.0,
        );
        let dr = Rotation3::from_scaled_axis(axis * (ang / 1.8));
        let r = dr.matrix() * t.fixed_view::<3, 3>(0, 0).into_owned();
        for i in 0..3 {
            for j in 0..3 {
                out[(i, j)] = r[(i, j)];
            }
        }
        out
    }

    #[test]
    fn a_looser_policy_admits_near_reachable_targets_and_the_default_stays_strict() {
        let mut rng = Rng(0xC0FF_EE00_1234_5678);
        let loose = TolerancePolicy {
            subproblem_numerical: 5e-3,
            ..POLICY
        };
        let (mut with_loose, mut with_default, n) = (0usize, 0usize, 200usize);
        for _ in 0..n {
            let q = rng.q5(0.8);
            let t = perturbed(&mut rng, &fk(&q), 1e-3, 0.01); // ~1 mm and ~0.6 degrees off
            let sols = solve(&t, None, None, false, loose, 15);
            let got: Vec<[f64; 5]> = sols.iter().flatten().copied().collect();
            for s in &got {
                assert!(
                    frob_residual(s, &t) <= 5e-3 + 1e-12,
                    "solution does not close to the policy"
                );
            }
            with_loose += (!got.is_empty()) as usize;
            with_default += (solve(&t, None, None, false, POLICY, 15)
                .iter()
                .flatten()
                .count()
                > 0) as usize;
        }
        std::println!("near-reachable targets with a solution: loose policy {with_loose}/{n}, default policy {with_default}/{n}");
        assert!(
            with_loose >= n * 95 / 100,
            "loose policy found a solution for only {with_loose}/{n}"
        );
        assert!(
            with_default <= n / 20,
            "the default policy must stay strict, but {with_default}/{n} closed"
        );
    }

    #[test]
    fn nearest_is_exact_for_reachable_poses_and_keeps_the_seed_branch() {
        let mut rng = Rng(0x0BAD_CAFE_F00D_0001);
        for case in 0..200 {
            let q = rng.q5(0.9);
            let t = fk(&q);
            let n = solve_nearest(
                &t,
                Some(&q),
                true,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            )
            .unwrap();
            assert!(
                n.position_error < 1e-6 && n.orientation_error < 1e-5,
                "case {case}: {n:?}"
            );
            assert!(
                q_eq_mod(&n.q, &q, 1e-5),
                "case {case}: left the seed branch: {:?} vs {q:?}",
                n.q
            );
            // without a seed it is still an exact solution
            let m = solve_nearest(
                &t,
                None,
                true,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            )
            .unwrap();
            assert!(
                m.position_error < 1e-6 && m.orientation_error < 1e-5,
                "case {case} (no seed): {m:?}"
            );
        }
    }

    #[test]
    fn nearest_never_does_worse_than_the_seed_and_improves_an_unreachable_pose() {
        let mut rng = Rng(0x1357_9BDF_2468_ACE0);
        let mut improved = 0usize;
        let n = 100;
        for _ in 0..n {
            let q = rng.q5(0.7);
            let t = perturbed(&mut rng, &fk(&q), 0.0, 0.3); // an orientation the arm cannot absorb
            let start = norm12(&weighted_residual12(&q, &t, DEFAULT_ROT_WEIGHT));
            let r = solve_nearest(
                &t,
                Some(&q),
                false,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            )
            .unwrap();
            let end = norm12(&weighted_residual12(&r.q, &t, DEFAULT_ROT_WEIGHT));
            assert!(
                end <= start + 1e-9,
                "least squares got worse: {start} -> {end}"
            );
            improved += (end < start - 1e-6) as usize;
            // the answer is a real configuration, so its errors are what FK says they are
            let (dp, da) = pose_errors(&r.q, &t);
            assert!(
                (dp - r.position_error).abs() < 1e-12 && (da - r.orientation_error).abs() < 1e-12
            );
        }
        assert!(
            improved >= n * 9 / 10,
            "expected the fit to improve on the seed, only {improved}/{n} did"
        );
    }

    #[test]
    fn nearest_tracks_a_noisy_target_to_within_the_noise() {
        let mut rng = Rng(0x2468_ACE0_1357_9BDF);
        for _ in 0..200 {
            let q = rng.q5(0.8);
            let t = perturbed(&mut rng, &fk(&q), 2e-3, 0.02);
            let r = solve_nearest(
                &t,
                Some(&q),
                true,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            )
            .unwrap();
            // the true configuration is within the noise, so the optimum cannot be farther
            assert!(
                r.position_error < 5e-3 && r.orientation_error < 0.04,
                "{r:?}"
            );
        }
    }

    #[test]
    fn nearest_reports_a_target_nowhere_near_the_arm() {
        let mut t = fk(&[0.0, -0.3, 0.5, -0.2, 0.0]);
        t[(0, 3)] += 5.0;
        let r = solve_nearest(
            &t,
            Some(&[0.0, -0.3, 0.5, -0.2, 0.0]),
            true,
            DEFAULT_ROT_WEIGHT,
            POLICY,
            NEAREST_MAX_ITERS,
        )
        .expect("the closest configuration is still returned");
        assert!(
            r.position_error > 4.0,
            "a target 5 m away cannot be within {} m",
            r.position_error
        );
    }

    #[test]
    fn nearest_respects_the_limits_and_rejects_a_nan_target() {
        let mut rng = Rng(0x7777_1111_9999_3333);
        for _ in 0..100 {
            let q = rng.q5(1.0);
            let t = perturbed(&mut rng, &fk(&q), 2e-3, 0.02);
            if let Some(r) = solve_nearest(
                &t,
                None,
                true,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            ) {
                assert!(in_limits(&r.q), "outside the limits: {:?}", r.q);
            }
        }
        let mut nan = fk(&[0.0; 5]);
        nan[(0, 3)] = f64::NAN;
        assert!(solve_nearest(
            &nan,
            None,
            true,
            DEFAULT_ROT_WEIGHT,
            POLICY,
            NEAREST_MAX_ITERS
        )
        .is_none());
    }

    /// Regression: a NaN in the target's bottom row is not read by the 12-vector residual the fit
    /// minimises, so an otherwise reachable pose still converged, and its NaN Frobenius closure
    /// residual compared false against the tolerance and was accepted. No solver may return a
    /// solution for a pose with a non-finite entry anywhere in it.
    #[test]
    fn a_non_finite_entry_in_the_target_is_never_a_solution() {
        let seed = [0.3, -0.4, 0.5, -0.2, 0.1];
        let reachable = fk(&seed);
        assert!(solve(&reachable, None, Some(&seed), true, POLICY, 15)[0].is_some());
        for bad in [f64::NAN, f64::INFINITY] {
            for (row, col) in [(3, 0), (3, 1), (3, 2), (3, 3), (0, 3), (1, 1)] {
                let mut t = reachable;
                t[(row, col)] = bad;
                let sols = solve(&t, None, Some(&seed), true, POLICY, 15);
                assert!(
                    sols.iter().all(Option::is_none),
                    "{bad} at ({row}, {col}): {sols:?}"
                );
                for kind in [IkKind::Fast, IkKind::Near] {
                    assert!(
                        solve_one(&t, &seed, kind, POLICY, 15).is_none(),
                        "{kind:?}: {bad} at ({row}, {col})"
                    );
                }
                assert!(
                    solve_nearest(
                        &t,
                        Some(&seed),
                        true,
                        DEFAULT_ROT_WEIGHT,
                        POLICY,
                        NEAREST_MAX_ITERS
                    )
                    .is_none(),
                    "nearest: {bad} at ({row}, {col})"
                );
            }
        }
    }

    /// Regression: near the shoulder singularity (target high and close to the base axis) the pan
    /// direction is ill-defined, and a fit started from a distant seed used to settle 10 to 55 cm off
    /// a target that is within a millimetre of reachable. The fixed fallback starts find the branch.
    #[test]
    fn nearest_finds_the_right_branch_near_the_shoulder_singularity_from_a_distant_seed() {
        use dexhal::math::pose_from_xyz_quat;
        let far_seed = [0.0, -0.3, 0.5, -0.2, 0.0];
        let cases: [([f64; 5], [f64; 7]); 2] = [
            (
                [
                    0.31318276845477616,
                    -0.49478767320101286,
                    -1.1508361482740317,
                    -0.9431281913741131,
                    1.5109157214393674,
                ],
                [
                    -0.10608015028932995,
                    0.03807046469115335,
                    0.4471396005557163,
                    -0.2641351632983188,
                    0.4093695179601097,
                    0.6777764884583094,
                    -0.5506979616519395,
                ],
            ),
            (
                [
                    -0.8433646172068047,
                    -0.6563568724215465,
                    -1.0685657735839245,
                    0.8861027771729375,
                    0.6274471378835987,
                ],
                [
                    0.08919002237283397,
                    0.04800752405528007,
                    0.47010814695054864,
                    -0.23602203254283477,
                    0.27139158282741194,
                    0.12304857109811318,
                    0.924932028894823,
                ],
            ),
        ];
        for (q_true, pose) in cases {
            let t = pose_from_xyz_quat(&pose).unwrap();
            // the configuration the target was made from is ~1 mm / 0.3 degrees away: the fit must beat that
            let own = {
                let (dp, da) = pose_errors(&q_true, &t);
                (dp, da)
            };
            assert!(
                own.0 < 2e-3 && own.1 < 0.02,
                "test case is not near-reachable: {own:?}"
            );
            let r = solve_nearest(
                &t,
                Some(&far_seed),
                true,
                DEFAULT_ROT_WEIGHT,
                POLICY,
                NEAREST_MAX_ITERS,
            )
            .unwrap();
            assert!(
                r.position_error < 5e-3 && r.orientation_error < 0.1,
                "from a distant seed the fit missed by {:.1} mm / {:.3} rad: {r:?}",
                r.position_error * 1e3,
                r.orientation_error
            );
        }
    }

    /// Brute force: `n` random starts over the whole `(-pi, pi]^5` cube (not the limits, and not the
    /// pan-aimed starts `solve` uses), every fit that closes, de-duplicated modulo `2*pi`.
    fn brute_force(t: &Pose, rng: &mut Rng, n: usize) -> Vec<[f64; 5]> {
        let mut found: Vec<[f64; 5]> = Vec::new();
        for _ in 0..n {
            let mut start = [0.0; 5];
            for v in start.iter_mut() {
                *v = PI * (2.0 * rng.next() - 1.0);
            }
            let refined = lm_refine_masked_analytic::<5, 5, _, _>(
                &start,
                &FREE,
                |q| pose_residual12(q, t),
                residual_jacobian,
                100,
            );
            if !refined.iter().all(|v| v.is_finite())
                || frob_residual(&refined, t) > POLICY.subproblem_numerical
            {
                continue;
            }
            let q = wrap_all(&refined);
            if !found.iter().any(|f| q_eq_mod(f, &q, 1e-4)) {
                found.push(q);
            }
        }
        found
    }

    /// `solve` has no proof of completeness (it is a fixed set of starts), so this checks it against a
    /// much larger independent set: every distinct solution that brute force finds, `solve` finds too.
    #[test]
    fn solve_finds_every_branch_the_starts_can_reach() {
        let mut rng = Rng(0x600D_F00D_5EED_0001);
        let (mut branches, mut multi) = (0usize, 0usize);
        for case in 0..40 {
            let q = rng.q5(0.95);
            let t = fk(&q);
            let reference = brute_force(&t, &mut rng, 300);
            assert!(
                reference.iter().any(|b| q_eq_mod(b, &q, 1e-4)),
                "case {case}: brute force missed the generating configuration"
            );
            let sols: Vec<[f64; 5]> = solve(&t, None, None, false, POLICY, 15)
                .iter()
                .flatten()
                .copied()
                .collect();
            // Two solutions closer than the policy's dedup tolerance are one solution to `solve` (this
            // happens at a singularity, where the elbow's two branches meet).
            for b in &reference {
                assert!(
                    sols.iter().any(|s| q_eq_mod(s, b, POLICY.subproblem_dedup)),
                    "case {case}: solve missed the branch {b:?} of q = {q:?}; it found {sols:?}"
                );
            }
            branches += reference.len();
            multi += (reference.len() > 1) as usize;
        }
        std::println!(
            "40 poses: {branches} branches found by brute force, {multi} poses with more than one"
        );
    }

    /// The aimed starts are an approximate model's solutions (see `aimed_starts`), so they must land
    /// close to the target in the real FK. This is what checks the hard-coded geometry.
    #[test]
    fn aimed_starts_are_close_to_a_solution() {
        let mut rng = Rng(0xA13D_57A7_0000_0001);
        let n = 500;
        let (mut worst_pos, mut worst_rot) = (0.0f64, 0.0f64);
        let (mut pos, mut rot) = (std::vec::Vec::new(), std::vec::Vec::new());
        let mut pan_err = 0.0f64;
        for _ in 0..n {
            let q = rng.q5(0.95);
            let t = fk(&q);
            // the target's own pan, roll and (for the better start) lift / elbow
            let (starts, n_starts) = aimed_starts(&t);
            let best = starts
                .iter()
                .take(n_starts)
                .map(|s| pose_errors(s, &t))
                .fold((f64::INFINITY, f64::INFINITY), |a, b| (a.0.min(b.0), a.1.min(b.1)));
            pos.push(best.0);
            rot.push(best.1);
            worst_pos = worst_pos.max(best.0);
            worst_rot = worst_rot.max(best.1);
            let d0 = libm::fabs(wrap_to_pi(pan_aim(&t) - q[0]));
            pan_err = pan_err.max(d0.min(PI - d0));
        }
        pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rot.sort_by(|a, b| a.partial_cmp(b).unwrap());
        std::println!(
            "aimed start error over {n} poses: position median {:.1} mm, 95% {:.1} mm, worst {:.1} mm; orientation median {:.3} rad, 95% {:.3}, worst {:.3}; pan aim worst {:.3} rad",
            pos[n / 2] * 1e3, pos[n * 95 / 100] * 1e3, worst_pos * 1e3, rot[n / 2], rot[n * 95 / 100], worst_rot, pan_err
        );
        assert!(pos[n * 95 / 100] < 0.02 && rot[n * 95 / 100] < 0.15, "the aimed starts are not close to the target");
    }

    /// The aiming's weak spot: a target on (or near) the pan axis, where the azimuth, and so the pan
    /// start, is ill-defined. Every branch brute force finds must still be found.
    #[test]
    fn solve_finds_every_branch_for_targets_near_the_pan_axis() {
        let mut rng = Rng(0x0A15_0000_C0DE_0001);
        let (mut done, mut tried) = (0usize, 0usize);
        while done < 40 {
            tried += 1;
            assert!(tried < 200_000, "could not sample targets near the pan axis");
            let q = rng.q5(1.0);
            let t = fk(&q);
            let r = libm::hypot(t[(0, 3)] - PAN_X, t[(1, 3)]);
            if r > 0.03 {
                continue;
            }
            done += 1;
            let reference = brute_force(&t, &mut rng, 300);
            let sols: Vec<[f64; 5]> = solve(&t, None, None, false, POLICY, 15)
                .iter()
                .flatten()
                .copied()
                .collect();
            for b in &reference {
                assert!(
                    sols.iter().any(|s| q_eq_mod(s, b, POLICY.subproblem_dedup)),
                    "near the pan axis (r = {r:.3} m): solve missed {b:?} of q = {q:?}; it found {sols:?}"
                );
            }
        }
        std::println!("40 targets within 3 cm of the pan axis, from {tried} samples");
    }

    /// A larger version of the completeness tests above (about 3300 poses, 6600 branches; too slow for a
    /// debug run). Run it after changing the starts:
    /// `cargo test --release --manifest-path repos/dexforge-lerobot/Cargo.toml --lib stress_completeness -- --ignored --nocapture`
    #[test]
    #[ignore = "slow: run with --release --ignored --nocapture"]
    fn stress_completeness() {
        let mut rng = Rng(0x57AE_55AA_0000_0001);
        let report = |name: &str, poses: &[(Pose, Vec<[f64; 5]>)]| {
            let t0 = std::time::Instant::now();
            let (mut miss, mut mp, mut nb) = (0usize, 0usize, 0usize);
            for (t, reference) in poses {
                let sols: Vec<[f64; 5]> = solve(t, None, None, false, POLICY, 15).iter().flatten().copied().collect();
                nb += reference.len();
                let m = reference.iter().filter(|b| !sols.iter().any(|s| q_eq_mod(s, b, POLICY.subproblem_dedup))).count();
                miss += m; mp += (m > 0) as usize;
            }
            std::println!("{name:<24} | missed {miss:3} of {nb:5} branches in {mp:3} of {:4} poses | {:5.1} us/call", poses.len(), t0.elapsed().as_secs_f64() * 1e6 / poses.len() as f64);
        };
        let sample = |n: usize, shrink: f64, near_axis: bool, rng: &mut Rng| -> Vec<(Pose, Vec<[f64; 5]>)> {
            let mut v = Vec::new();
            while v.len() < n {
                let q = rng.q5(shrink);
                let t = fk(&q);
                if near_axis && libm::hypot(t[(0, 3)] - PAN_X, t[(1, 3)]) > 0.03 { continue; }
                let r = brute_force(&t, rng, 300);
                v.push((t, r));
            }
            v
        };
        let general = sample(2000, 0.95, false, &mut rng);
        let limits_ = sample(1000, 1.0, false, &mut rng);
        let axis = sample(300, 1.0, true, &mut rng);
        report("general (0.95 of range)", &general);
        report("full joint range", &limits_);
        report("within 3 cm of pan axis", &axis);
    }
}
