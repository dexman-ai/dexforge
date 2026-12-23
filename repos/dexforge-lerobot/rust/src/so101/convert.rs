//! Unit conversion between the dexhal contract (SI) and the jaw's position counts (`no_std`).
//!
//! Same format as `GripperScale` in the UR driver (`dexforge-ur`, `ur::convert`): calibrated endpoint
//! counts, the width at the open end, and the speed / force ranges that the 0-255 bytes of a command
//! span. Here the counts are the raw `Present_Position` / `Goal_Position` ticks of the jaw's Feetech
//! STS3215 (0..4095 is one revolution), and whichever end has the smaller count is the closed end
//! (on the arm this was built for the jaw closes DOWN the scale; the conversion does not care).
//!
//! The speed and force bytes are the contract's own 0-255 scale. The transport that will talk to the
//! servo owns the last step, from a byte to the register it drives (`Goal_Velocity`, `Torque_Limit`).

/// Jaw conversion between SI units and servo counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperScale {
    /// Count of the fully open position.
    pub open: i32,
    /// Count of the fully closed position.
    pub closed: i32,
    /// Width at `open` (m).
    pub max_width: f64,
    /// Speed range mapped to counts 0-255 (m/s).
    pub speed_range: [f64; 2],
    /// Force range mapped to counts 0-255 (N).
    pub force_range: [f64; 2],
}

/// Values of one gripper command: position (servo counts), speed and force (0-255).
pub type GripperCounts = [i32; 3];

/// Hold: the position target of `-1` leaves the jaw where it is.
pub const GRIPPER_HOLD: GripperCounts = [-1, 0, 0];

impl GripperScale {
    /// Whether the endpoints and the width describe a calibrated jaw.
    pub fn calibrated(&self) -> bool {
        self.open != self.closed && self.max_width.is_finite() && self.max_width > 0.0
    }

    /// Width (m) -> position count. `>= max_width` is `open`, `<= 0` is `closed`.
    pub fn width_to_counts(&self, width: f64) -> i32 {
        let span = (self.closed - self.open) as f64;
        let w = width.clamp(0.0, self.max_width);
        let c = self.closed as f64 - span * w / self.max_width;
        let (lo, hi) = (self.open.min(self.closed), self.open.max(self.closed));
        (libm::round(c) as i32).clamp(lo, hi)
    }

    /// Position count -> width (m); `NAN` while the jaw is not calibrated.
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

    /// Speed (m/s) -> count 0-255.
    pub fn speed_to_counts(&self, speed: f64) -> i32 {
        Self::to_byte(speed, self.speed_range)
    }

    /// Force (N) -> count 0-255.
    pub fn force_to_counts(&self, force: f64) -> i32 {
        Self::to_byte(force, self.force_range)
    }

    /// Counts of a command; `None` means hold (NaN width). A NaN speed or force uses the middle of
    /// the range.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The jaw of the arm this was built for: closes down the scale (open 3324, closed 1900).
    const JAW: GripperScale = GripperScale {
        open: 3324,
        closed: 1900,
        max_width: 0.07,
        speed_range: [0.005, 0.06],
        force_range: [2.0, 20.0],
    };

    #[test]
    fn endpoints_map_both_ways_when_closing_is_down_the_scale() {
        assert_eq!(JAW.width_to_counts(0.07), 3324);
        assert_eq!(JAW.width_to_counts(1.0), 3324); // wider than the jaw opens: open
        assert_eq!(JAW.width_to_counts(0.0), 1900);
        assert_eq!(JAW.width_to_counts(-1.0), 1900); // negative: closed
        assert!((JAW.counts_to_width(3324) - 0.07).abs() < 1e-12);
        assert!(JAW.counts_to_width(1900).abs() < 1e-12);
        // Half the width is half the counts, and it round-trips within one tick (0.07 / 1424 m).
        assert_eq!(JAW.width_to_counts(0.035), 2612);
        assert!((JAW.counts_to_width(2612) - 0.035).abs() < 0.07 / 1424.0);
    }

    #[test]
    fn counts_beyond_the_endpoints_are_clamped_to_the_range() {
        assert!((JAW.counts_to_width(4095) - 0.07).abs() < 1e-12); // past open
        assert!(JAW.counts_to_width(0).abs() < 1e-12); // past closed
    }

    #[test]
    fn closing_up_the_scale_gives_the_same_widths() {
        // The same jaw mounted the other way: the endpoints swap, the widths do not.
        let up = GripperScale {
            open: 1900,
            closed: 3324,
            ..JAW
        };
        assert_eq!(up.width_to_counts(0.07), 1900);
        assert_eq!(up.width_to_counts(0.0), 3324);
        assert!((up.counts_to_width(2612) - 0.035).abs() < 0.07 / 1424.0);
    }

    #[test]
    fn speed_and_force_span_the_byte() {
        assert_eq!(JAW.speed_to_counts(0.005), 0);
        assert_eq!(JAW.speed_to_counts(0.06), 255);
        assert_eq!(JAW.speed_to_counts(10.0), 255);
        assert_eq!(JAW.force_to_counts(20.0), 255);
        assert_eq!(JAW.force_to_counts(0.0), 0);
    }

    #[test]
    fn command_holds_on_nan_width_and_defaults_speed_and_force_to_the_middle() {
        assert_eq!(JAW.command(f64::NAN, 0.03, 10.0), None);
        assert_eq!(JAW.command(0.07, 0.06, 2.0), Some([3324, 255, 0]));
        let mid = JAW.command(0.0, f64::NAN, f64::NAN).unwrap();
        assert_eq!(mid, [1900, 128, 128]);
    }

    #[test]
    fn an_uncalibrated_jaw_reports_nan() {
        let flat = GripperScale {
            closed: 3324,
            ..JAW
        };
        assert!(!flat.calibrated());
        assert!(flat.counts_to_width(3324).is_nan());
        let no_width = GripperScale {
            max_width: f64::NAN,
            ..JAW
        };
        assert!(!no_width.calibrated());
        assert!(no_width.counts_to_width(2612).is_nan());
        assert!(!GripperScale {
            max_width: 0.0,
            ..JAW
        }
        .calibrated());
    }
}
