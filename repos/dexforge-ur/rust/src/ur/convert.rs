//! Unit and representation conversions between dexhal and the UR controller
//! (`no_std`, allocation-free).

use libm::{atan2, cos, floor, sin, sqrt};

/// `[qx, qy, qz, qw]` → rotation vector (axis · angle, angle in `[0, π]`).
pub fn quat_to_rotvec(q: [f64; 4]) -> [f64; 3] {
    let [mut x, mut y, mut z, mut w] = q;
    let n = sqrt(x * x + y * y + z * z + w * w);
    if n > 0.0 {
        x /= n;
        y /= n;
        z /= n;
        w /= n;
    }
    if w < 0.0 {
        x = -x;
        y = -y;
        z = -z;
        w = -w;
    }
    let s = sqrt(x * x + y * y + z * z);
    if s < 1e-12 {
        // small angle: angle ≈ 2 s, axis·angle ≈ 2 (x, y, z)
        return [2.0 * x, 2.0 * y, 2.0 * z];
    }
    let angle = 2.0 * atan2(s, w);
    let k = angle / s;
    [x * k, y * k, z * k]
}

/// Rotation vector → `[qx, qy, qz, qw]`.
pub fn rotvec_to_quat(r: [f64; 3]) -> [f64; 4] {
    let angle = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if angle < 1e-12 {
        return [0.5 * r[0], 0.5 * r[1], 0.5 * r[2], 1.0];
    }
    let s = sin(0.5 * angle) / angle;
    [r[0] * s, r[1] * s, r[2] * s, cos(0.5 * angle)]
}

/// dexhal pose `[x, y, z, qx, qy, qz, qw]` → UR pose `[x, y, z, rx, ry, rz]`.
pub fn pose7_to_ur(p: &[f64; 7]) -> [f64; 6] {
    let r = quat_to_rotvec([p[3], p[4], p[5], p[6]]);
    [p[0], p[1], p[2], r[0], r[1], r[2]]
}

/// UR pose `[x, y, z, rx, ry, rz]` → dexhal pose `[x, y, z, qx, qy, qz, qw]`.
pub fn ur_to_pose7(p: &[f64; 6]) -> [f64; 7] {
    let q = rotvec_to_quat([p[3], p[4], p[5]]);
    [p[0], p[1], p[2], q[0], q[1], q[2], q[3]]
}

/// Wire modulus of the µs timestamp (C1).
pub const TIMESTAMP_MODULUS: i64 = 1 << 31;

/// `floor(t · 10⁶) mod 2³¹` (C1): a non-negative wrapping µs counter.
pub fn timestamp_to_wire(t_s: f64) -> i32 {
    let us = floor(t_s * 1e6 + 0.5) as i64;
    us.rem_euclid(TIMESTAMP_MODULUS) as i32
}

/// Controller time `t_s` (`hw_timestamp`, which UR reports to the ms) in ms,
/// mod 2³¹ (WI-39); `0` when `t_s` is not finite.
pub fn hw_timestamp_to_wire(t_s: f64) -> i32 {
    if !t_s.is_finite() {
        return 0;
    }
    (floor(t_s * 1e3 + 0.5) as i64).rem_euclid(TIMESTAMP_MODULUS) as i32
}

/// Wrap-safe difference `a − b` of two wire timestamps, in µs (the script
/// rule `d = a − b; if d < 0: d += 2³¹`).
pub fn wire_diff(a: i32, b: i32) -> i64 {
    let d = a as i64 - b as i64;
    if d < 0 {
        d + TIMESTAMP_MODULUS
    } else {
        d
    }
}

/// dexhal row-major 3×3 inertia → UR `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
pub fn inertia_to_ur(i: &[[f64; 3]; 3]) -> [f64; 6] {
    [i[0][0], i[1][1], i[2][2], i[0][1], i[0][2], i[1][2]]
}

/// dexhal gravity acceleration (base frame, e.g. `[0, 0, −9.81]`) → the UR
/// `set_gravity` direction, which points opposite (`[0, 0, 9.81]` upright).
pub fn gravity_to_ur(g: &[f64; 3]) -> [f64; 3] {
    [-g[0], -g[1], -g[2]]
}

/// Robotiq-style gripper conversion between SI units and register counts
/// (C10).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperScale {
    /// Count of the fully open position.
    pub open: i32,
    /// Count of the fully closed position.
    pub closed: i32,
    /// Width at `open` (m).
    pub max_width: f64,
    /// Speed range mapped to counts 0–255 (m/s).
    pub speed_range: [f64; 2],
    /// Force range mapped to counts 0–255 (N).
    pub force_range: [f64; 2],
}

/// Values of one gripper command in counts.
pub type GripperCounts = [i32; 3];

/// Hold: the gripper thread keeps its current target.
pub const GRIPPER_HOLD: GripperCounts = [-1, 0, 0];

impl GripperScale {
    /// Whether the endpoints describe a calibrated gripper.
    pub fn calibrated(&self) -> bool {
        self.open != self.closed
    }

    /// Width (m) → position count. `≥ max_width` is `open`, `≤ 0` is
    /// `closed`.
    pub fn width_to_counts(&self, width: f64) -> i32 {
        let span = (self.closed - self.open) as f64;
        let w = width.clamp(0.0, self.max_width);
        let c = self.closed as f64 - span * w / self.max_width;
        let (lo, hi) = (self.open.min(self.closed), self.open.max(self.closed));
        (libm::round(c) as i32).clamp(lo, hi)
    }

    /// Position count → width (m).
    pub fn counts_to_width(&self, counts: i32) -> f64 {
        if !self.calibrated() {
            return f64::NAN;
        }
        let span = (self.closed - self.open) as f64;
        (self.max_width * (self.closed - counts) as f64 / span).clamp(0.0, self.max_width)
    }

    fn to_byte(v: f64, range: [f64; 2]) -> i32 {
        let f = (v - range[0]) / (range[1] - range[0]);
        libm::round(f.clamp(0.0, 1.0) * 255.0) as i32
    }

    /// Speed (m/s) → count 0–255.
    pub fn speed_to_counts(&self, speed: f64) -> i32 {
        Self::to_byte(speed, self.speed_range)
    }

    /// Force (N) → count 0–255.
    pub fn force_to_counts(&self, force: f64) -> i32 {
        Self::to_byte(force, self.force_range)
    }

    /// Counts of a command; `None` means hold (NaN width). A NaN speed or
    /// force uses the middle of the range.
    pub fn command(&self, width: f64, speed: f64, force: f64) -> Option<GripperCounts> {
        if !width.is_finite() {
            return None;
        }
        let mid = |r: [f64; 2]| 0.5 * (r[0] + r[1]);
        let speed = if speed.is_finite() {
            speed
        } else {
            mid(self.speed_range)
        };
        let force = if force.is_finite() {
            force
        } else {
            mid(self.force_range)
        };
        Some([
            self.width_to_counts(width),
            self.speed_to_counts(speed),
            self.force_to_counts(force),
        ])
    }
}

/// Reflex threshold on the wire: finite and > 0 is enabled, else −1
/// (URScript has no safe NaN handling).
pub fn threshold_to_wire(t: f64) -> f64 {
    if t.is_finite() && t > 0.0 {
        t
    } else {
        -1.0
    }
}

/// `reflex_action_code` on the wire: NaN (or out of range) is −1.
pub fn reflex_action_to_wire(code: f64) -> i32 {
    if code.is_finite() && (0.0..=2.0).contains(&code) {
        libm::round(code) as i32
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol)
    }

    #[test]
    fn quaternion_rotation_vector_round_trip() {
        let cases: [[f64; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [1e-9, -2e-9, 0.0],
            [0.3, -0.2, 0.1],
            [0.0, 0.0, 3.1],
            [2.0, 1.0, -0.5],
            [-1.2, 0.4, 2.2],
        ];
        for r in cases {
            let q = rotvec_to_quat(r);
            assert!((q.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(close(&quat_to_rotvec(q), &r, 1e-9), "{r:?}");
            let neg = [-q[0], -q[1], -q[2], -q[3]];
            assert!(close(&quat_to_rotvec(neg), &r, 1e-9));
        }
        let p = [0.1, 0.2, 0.3, 0.4, -0.5, 0.6];
        assert!(close(&pose7_to_ur(&ur_to_pose7(&p)), &p, 1e-12));
    }

    #[test]
    fn timestamp_wire_encoding_wraps() {
        assert_eq!(timestamp_to_wire(0.0), 0);
        assert_eq!(timestamp_to_wire(1.5), 1_500_000);
        let wrap = TIMESTAMP_MODULUS as f64 / 1e6;
        assert_eq!(timestamp_to_wire(wrap), 0);
        assert_eq!(timestamp_to_wire(wrap + 0.000_002), 2);
        assert_eq!(timestamp_to_wire(-0.000_001), i32::MAX);
        let a = timestamp_to_wire(wrap + 0.001);
        let b = timestamp_to_wire(wrap - 0.001);
        assert_eq!(wire_diff(a, b), 2000);
        assert_eq!(wire_diff(b, b), 0);
    }

    #[test]
    fn hw_timestamp_wire_encoding_wraps() {
        assert_eq!(hw_timestamp_to_wire(23648.812), 23_648_812);
        assert_eq!(hw_timestamp_to_wire(f64::NAN), 0);
        let wrap = TIMESTAMP_MODULUS as f64 * 1e-3;
        let (a, b) = (
            hw_timestamp_to_wire(wrap + 0.004),
            hw_timestamp_to_wire(wrap - 0.006),
        );
        assert_eq!(a, 4);
        assert_eq!(wire_diff(a, b), 10);
    }

    #[test]
    fn gripper_conversion() {
        let g = GripperScale {
            open: 3,
            closed: 228,
            max_width: 0.085,
            speed_range: [0.02, 0.15],
            force_range: [20.0, 235.0],
        };
        assert_eq!(g.width_to_counts(0.085), 3);
        assert_eq!(g.width_to_counts(1.0), 3);
        assert_eq!(g.width_to_counts(0.0), 228);
        assert_eq!(g.width_to_counts(-1.0), 228);
        assert!((g.counts_to_width(3) - 0.085).abs() < 1e-12);
        assert!((g.counts_to_width(228)).abs() < 1e-12);
        let mid = g.width_to_counts(0.0425);
        assert!((g.counts_to_width(mid) - 0.0425).abs() < 0.001);
        assert_eq!(g.speed_to_counts(0.02), 0);
        assert_eq!(g.speed_to_counts(0.15), 255);
        assert_eq!(g.force_to_counts(235.0), 255);
        assert_eq!(g.force_to_counts(0.0), 0);
        assert_eq!(g.command(f64::NAN, 0.1, 50.0), None);
        assert_eq!(g.command(0.085, 0.15, 20.0), Some([3, 255, 0]));
        let flat = GripperScale { closed: 3, ..g };
        assert!(!flat.calibrated());
        assert!(flat.counts_to_width(3).is_nan());
    }

    #[test]
    fn reflex_wire_encoding() {
        assert_eq!(threshold_to_wire(f64::NAN), -1.0);
        assert_eq!(threshold_to_wire(0.0), -1.0);
        assert_eq!(threshold_to_wire(5.0), 5.0);
        assert_eq!(reflex_action_to_wire(f64::NAN), -1);
        assert_eq!(reflex_action_to_wire(1.0), 1);
        assert_eq!(reflex_action_to_wire(7.0), -1);
    }

    #[test]
    fn payload_conventions() {
        let i = [[1.0, 4.0, 5.0], [4.0, 2.0, 6.0], [5.0, 6.0, 3.0]];
        assert_eq!(inertia_to_ur(&i), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(gravity_to_ur(&[0.0, 0.0, -9.81]), [0.0, 0.0, 9.81]);
    }
}
