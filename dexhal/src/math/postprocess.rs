//! Arm-agnostic post-processing utilities for IK solutions.
//!
//! Port of `ssik.postprocess`. These are composable filters that operate on
//! the raw geometric solution sets returned by the analytical IK kernels.
//!
//! # What lives here
//!
//! * [`respect_limits`] — drop solutions outside joint-limit ranges
//! * [`wrap_to_limits`] — try `q ± 2π` integer wraps to bring into range
//! * [`nearest_to_seed`] — sort solutions by wrap-to-pi joint-space distance
//! * [`unwrap_to_seed`] — move joints by whole turns onto the seed's turn
//! * [`nearest_travel_to_seed`] — unwrap, then sort by actual joint travel
//!
//! # `no_std`
//!
//! All functions operate on fixed-size arrays (no `Vec`, no heap). The
//! generic `N` parameter is the DOF (number of joints). Solutions are
//! represented as `[f64; N]` joint-angle arrays.

use core::f64::consts::PI;
use crate::math::ssik_core::wrap_to_pi;

/// Joint limit specification: `(lower, upper)` bounds in radians.
/// Use `None` for unconstrained (continuous) joints.
pub type JointLimit = Option<(f64, f64)>;

/// Check whether all joints in `q` satisfy the given limits.
///
/// Joints with `limits[i] = None` are unconstrained and always pass.
/// Values exactly on the boundary are accepted.
///
/// Mirrors `ssik.postprocess.respect_limits` (single-solution predicate).
#[inline]
pub fn within_limits<const N: usize>(q: &[f64; N], limits: &[JointLimit; N]) -> bool {
    for i in 0..N {
        if let Some((lo, hi)) = limits[i] {
            if q[i] < lo || q[i] > hi {
                return false;
            }
        }
    }
    true
}

/// Filter an array of solutions, keeping only those within joint limits.
///
/// `solutions` has `count` valid entries on input. Returns the new count of
/// valid entries (compacted to the front). Mirrors `ssik.postprocess.respect_limits`.
pub fn respect_limits<const N: usize>(
    solutions: &mut [[f64; N]],
    count: usize,
    limits: &[JointLimit; N],
) -> usize {
    let mut out = 0usize;
    for i in 0..count {
        if within_limits(&solutions[i], limits) {
            solutions[out] = solutions[i];
            out += 1;
        }
    }
    out
}

/// Try wrapping each joint by `±2π` integer multiples to bring it into range.
///
/// For each joint, if already in range it is left unchanged (implicit k=0).
/// Otherwise searches `k ∈ {+1, -1, +2, -2}` (smallest `|k|` first). Joints
/// with `limits[i] = None` are left unchanged.
///
/// Mirrors `ssik.postprocess.wrap_to_limits`.
pub fn wrap_to_limits<const N: usize>(
    solutions: &mut [[f64; N]],
    count: usize,
    limits: &[JointLimit; N],
) {
    let two_pi = 2.0 * PI;
    for idx in 0..count {
        for i in 0..N {
            if let Some((lo, hi)) = limits[i] {
                let q_i = solutions[idx][i];
                if q_i >= lo && q_i <= hi {
                    continue;
                }
                // Try wraps with smallest |k| first.
                let wraps: [i32; 4] = [1, -1, 2, -2];
                for &k in wraps.iter() {
                    let candidate = q_i + two_pi * (k as f64);
                    if candidate >= lo && candidate <= hi {
                        solutions[idx][i] = candidate;
                        break;
                    }
                }
            }
        }
    }
}

/// Move each joint of `q` by whole turns to the value nearest `seed`
/// (`seed + wrap_to_pi(q - seed)`) when that value satisfies `limits`.
///
/// The pose is unchanged (revolute joints), but the joint vector lands on
/// the seed's turn, so commanding it does not rotate a joint by ~2π.
#[inline]
pub fn unwrap_to_seed<const N: usize>(q: &mut [f64; N], seed: &[f64; N], limits: &[JointLimit; N]) {
    for i in 0..N {
        let near = seed[i] + wrap_to_pi(q[i] - seed[i]);
        if limits[i].is_none_or(|(lo, hi)| near >= lo && near <= hi) {
            q[i] = near;
        }
    }
}

/// [`unwrap_to_seed`] every solution, then sort them by ascending joint
/// travel from `seed` (plain L2, not modulo 2π).
///
/// Unlike [`nearest_to_seed`] this ranks by the motion that commanding the
/// solution actually takes: when a limit stops a joint from being moved onto
/// the seed's turn, that joint really has to travel the long way round.
/// Stable: ties preserve input order.
pub fn nearest_travel_to_seed<const N: usize>(
    solutions: &mut [[f64; N]],
    count: usize,
    seed: &[f64; N],
    limits: &[JointLimit; N],
) {
    for q in solutions[..count].iter_mut() {
        unwrap_to_seed(q, seed, limits);
    }
    let travel = |q: &[f64; N]| {
        let mut sum = 0.0;
        for i in 0..N {
            let d = q[i] - seed[i];
            sum += d * d;
        }
        sum
    };
    for i in 1..count {
        let key = solutions[i];
        let key_dist = travel(&key);
        let mut j = i;
        while j > 0 && travel(&solutions[j - 1]) > key_dist {
            solutions[j] = solutions[j - 1];
            j -= 1;
        }
        solutions[j] = key;
    }
}

/// Compute wrap-to-pi L2 distance between two joint configurations.
///
/// Treats angle differences modulo 2π, appropriate for revolute joints.
#[inline]
pub fn wrap_distance<const N: usize>(q: &[f64; N], seed: &[f64; N]) -> f64 {
    let mut sum = 0.0;
    for i in 0..N {
        let d = wrap_to_pi(q[i] - seed[i]);
        sum += d * d;
    }
    libm::sqrt(sum)
}

/// Sort solutions by ascending wrap-to-pi distance to a seed configuration.
///
/// Only the first `count` entries of `solutions` are considered. Uses
/// insertion sort (bounded, O(n²) for small n — typical IK sets have ≤16
/// solutions). Stable: ties preserve input order.
///
/// Mirrors `ssik.postprocess.nearest_to_seed`.
pub fn nearest_to_seed<const N: usize>(
    solutions: &mut [[f64; N]],
    count: usize,
    seed: &[f64; N],
) {
    // Insertion sort — bounded iterations for the small solution sets
    // produced by analytical IK (≤ 16 for most arms).
    for i in 1..count {
        let key = solutions[i];
        let key_dist = wrap_distance(&key, seed);
        let mut j = i;
        while j > 0 && wrap_distance(&solutions[j - 1], seed) > key_dist {
            solutions[j] = solutions[j - 1];
            j -= 1;
        }
        solutions[j] = key;
    }
}

/// Check if two joint configurations are close within `tol` (modulo 2π per joint).
///
/// Returns `true` if `|wrap_to_pi(a[i] - b[i])| <= tol` for all joints.
#[inline]
pub fn q_close<const N: usize>(a: &[f64; N], b: &[f64; N], tol: f64) -> bool {
    for i in 0..N {
        if libm::fabs(wrap_to_pi(a[i] - b[i])) > tol {
            return false;
        }
    }
    true
}

/// Deduplicate solutions by wrap-to-pi closeness, keeping lower-residual representatives.
///
/// Takes `count` solutions from `solutions` (each paired with a residual in
/// `residuals`) and writes the deduplicated set into `out_solutions` and
/// `out_residuals`. Returns the count of unique solutions.
///
/// When two solutions are within `tol` of each other (modulo 2π), keeps the one
/// with the smaller residual. This matches the semantics of the 7R drivers'
/// per-arm `dedup7` functions.
///
/// # Generics
/// - `N`: Number of joints (DOF)
/// - `MAX`: Maximum capacity of the solution arrays
pub fn dedup_solutions<const N: usize, const MAX: usize>(
    solutions: &[[f64; N]; MAX],
    residuals: &[f64; MAX],
    count: usize,
    out_solutions: &mut [[f64; N]; MAX],
    out_residuals: &mut [f64; MAX],
    tol: f64,
) -> usize {
    let mut m = 0usize;
    for i in 0..count {
        let mut dup = usize::MAX;
        for j in 0..m {
            if q_close(&solutions[i], &out_solutions[j], tol) {
                dup = j;
                break;
            }
        }
        if dup == usize::MAX {
            // Not a duplicate: add as new entry
            out_solutions[m] = solutions[i];
            out_residuals[m] = residuals[i];
            m += 1;
        } else if residuals[i] < out_residuals[dup] {
            // Is a duplicate, but has lower residual: replace
            out_solutions[dup] = solutions[i];
            out_residuals[dup] = residuals[i];
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    #[test]
    fn within_limits_all_pass() {
        let q = [0.0, 1.0, -0.5];
        let limits: [JointLimit; 3] = [Some((-PI, PI)), Some((0.0, 2.0)), Some((-1.0, 0.0))];
        assert!(within_limits(&q, &limits));
    }

    #[test]
    fn within_limits_fail() {
        let q = [0.0, 3.0, -0.5];
        let limits: [JointLimit; 3] = [Some((-PI, PI)), Some((0.0, 2.0)), Some((-1.0, 0.0))];
        assert!(!within_limits(&q, &limits));
    }

    #[test]
    fn within_limits_unconstrained() {
        let q = [100.0, -999.0];
        let limits: [JointLimit; 2] = [None, None];
        assert!(within_limits(&q, &limits));
    }

    #[test]
    fn respect_limits_filters() {
        let mut sols = [[0.5, 0.5], [5.0, 0.5], [0.1, 0.1], [0.0; 2]];
        let limits: [JointLimit; 2] = [Some((-1.0, 1.0)), Some((-1.0, 1.0))];
        let n = respect_limits(&mut sols, 3, &limits);
        assert_eq!(n, 2);
        assert_eq!(sols[0], [0.5, 0.5]);
        assert_eq!(sols[1], [0.1, 0.1]);
    }

    #[test]
    fn wrap_to_limits_wraps_correctly() {
        // Joint at 7.0 rad should wrap to 7.0 - 2*pi ≈ 0.717
        let mut sols = [[7.0_f64; 1]];
        let limits: [JointLimit; 1] = [Some((-PI, PI))];
        wrap_to_limits(&mut sols, 1, &limits);
        assert!(
            sols[0][0] >= -PI && sols[0][0] <= PI,
            "wrapped value {} not in [-pi, pi]",
            sols[0][0]
        );
        let expected = 7.0 - 2.0 * PI;
        assert!((sols[0][0] - expected).abs() < 1e-10);
    }

    #[test]
    fn nearest_travel_to_seed_ranks_by_motion_after_unwrapping() {
        let limits = [Some((-2.0 * PI, 2.0 * PI)), None];
        let seed = [6.0, 0.0];
        // Joint 0 at 0.05 is 0.33 rad from the seed modulo 2π, but its seed
        // turn (6.33) is past +2π: commanding it travels ~5.95 rad.
        // Joint 1 of the second is one turn up but unlimited, so it unwraps.
        let mut sols = [[0.05, 0.0], [5.0, 2.0 * PI + 1.0]];
        assert!(wrap_distance(&sols[0], &seed) < wrap_distance(&sols[1], &seed));
        nearest_travel_to_seed(&mut sols, 2, &seed, &limits);
        assert!((sols[0][0] - 5.0).abs() < 1e-12 && (sols[0][1] - 1.0).abs() < 1e-12);
        assert!((sols[1][0] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn wrap_distance_zero_for_same() {
        let q = [1.0, 2.0, 3.0];
        assert!(wrap_distance(&q, &q) < 1e-15);
    }

    #[test]
    fn wrap_distance_modular() {
        // q differs by 2*pi in each joint -> distance should be ~0
        let q1 = [0.0, 0.0];
        let q2 = [2.0 * PI, -2.0 * PI];
        assert!(wrap_distance(&q1, &q2) < 1e-10);
    }

    #[test]
    fn nearest_to_seed_sorts() {
        let seed = [0.0, 0.0];
        let mut sols = [[3.0, 3.0], [0.1, 0.1], [1.0, 1.0], [0.0; 2]];
        nearest_to_seed(&mut sols, 3, &seed);
        // After sort: [0.1,0.1] closest, then [1,1], then [3,3]
        assert_eq!(sols[0], [0.1, 0.1]);
        assert_eq!(sols[1], [1.0, 1.0]);
        assert_eq!(sols[2], [3.0, 3.0]);
    }
}
