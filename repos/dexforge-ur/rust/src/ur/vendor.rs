//! The UR-specific `ur:` section of a variant manifest (`no_std`).
//!
//! dexhal's manifest parser rejects unknown keys, so the vendor data lives in
//! a trailing top-level `ur:` section that [`split_manifest`] cuts off before
//! the text reaches [`dexhal::math::ArmManifest::from_text`]. Everything here
//! is static per variant (gripper presence and counts, detector defaults,
//! lifecycle policy); runtime changes go through config blocks.

/// Gripper declared by the variant (C10: presence is static).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GripperModel {
    None,
    /// Robotiq 2F-85 / 2F-140 through the Robotiq URCap socket (rqlib).
    Robotiq,
}

/// Parsed `ur:` section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UrConfig {
    pub gripper: GripperModel,
    /// Controller (script) rate in Hz: 500 on e-Series, 125 on CB3. The
    /// manifest's `control_freq_hz` is the kernel rate: equal to this for a
    /// dense reference, lower for waypoint mode (D1).
    pub controller_freq_hz: u32,
    /// Calibrated endpoints (counts), loaded into the script as constants.
    pub gripper_open_counts: i32,
    pub gripper_closed_counts: i32,
    /// Speed range mapped to counts 0–255 (m/s).
    pub gripper_speed_range: [f64; 2],
    /// Force range mapped to counts 0–255 (N).
    pub gripper_force_range: [f64; 2],
    /// Per-axis EMA time constant of the script's wrench filter (s, C4).
    pub native_filter_tau: f64,
    /// Radial contact deadband (N, N·m): drives `in_contact`.
    pub contact_force: f64,
    pub contact_torque: f64,
    /// Safety limit on the raw wrench (N, N·m): latches reflex code 2.
    pub safety_force: f64,
    pub safety_torque: f64,
    /// Joint speed below which the arm counts as standing still (rad/s).
    pub standstill_eps: f64,
    /// Slope of the linear region of the servo correction (1/s, D5).   
    pub servo_gain: f64,
    /// Fraction of the waypoint-lead error (lead − period) removed per
    /// waypoint, 0 < g ≤ 1 (D1): bounds the latency under a host/controller
    /// clock-rate mismatch.
    pub waypoint_drift_gain: f64,
    /// Admittance defaults until a block 3 arrives (kg, kg·m²; N·s/m, N·m·s/rad).
    pub admittance_mass: [f64; 6],
    pub admittance_damping: [f64; 6],
    /// Gains of the YIELD reflex (zero-stiffness admittance).
    pub yield_mass: [f64; 6],
    pub yield_damping: [f64; 6],
    /// Accept config block 5 (test wrench injection). Simulation only.
    pub test_injection: bool,
    /// `disconnect` powers the arm off (brakes engaged); default: safe hold.
    pub disconnect_power_off: bool,
}

impl UrConfig {
    pub const DEFAULT: UrConfig = UrConfig {
        gripper: GripperModel::None,
        controller_freq_hz: 500,
        gripper_open_counts: 0,
        gripper_closed_counts: 0,
        gripper_speed_range: [0.02, 0.15],
        gripper_force_range: [20.0, 235.0],
        native_filter_tau: 0.02,
        contact_force: 3.0,
        contact_torque: 0.5,
        safety_force: 50.0,
        safety_torque: 50.0,
        standstill_eps: 0.001,
        servo_gain: 20.0,
        waypoint_drift_gain: 0.1,
        admittance_mass: [10.0, 10.0, 10.0, 0.5, 0.5, 0.5],
        admittance_damping: [200.0, 200.0, 200.0, 10.0, 10.0, 10.0],
        yield_mass: [5.0, 5.0, 5.0, 0.2, 0.2, 0.2],
        yield_damping: [50.0, 50.0, 50.0, 2.0, 2.0, 2.0],
        test_injection: false,
        disconnect_power_off: false,
    };
}

impl Default for UrConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why the `ur:` section did not parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VendorError {
    /// 1-based line within the whole manifest text.
    pub line: usize,
    pub kind: VendorErrorKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VendorErrorKind {
    UnknownKey,
    InvalidValue,
    /// The gripper is declared but its endpoints are equal (C10).
    UncalibratedGripper,
}

/// Split manifest text into the dexhal part and the `ur:` section body
/// (empty when absent). The section must be the last top-level key.
pub fn split_manifest(text: &'static str) -> (&'static str, &'static str, usize) {
    let mut offset = 0;
    let mut line_no = 1;
    for line in text.split_inclusive('\n') {
        if line.trim_end() == "ur:" {
            return (&text[..offset], &text[offset + line.len()..], line_no);
        }
        offset += line.len();
        line_no += 1;
    }
    (text, "", line_no)
}

fn parse_f64(v: &str) -> Option<f64> {
    let x: f64 = v.trim().parse().ok()?;
    x.is_finite().then_some(x)
}

fn parse_list<const N: usize>(v: &str) -> Option<[f64; N]> {
    let body = v.trim().strip_prefix('[')?.strip_suffix(']')?;
    let mut out = [0.0; N];
    let mut n = 0;
    for item in body.split(',') {
        *out.get_mut(n)? = parse_f64(item)?;
        n += 1;
    }
    (n == N).then_some(out)
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn positive(x: Option<f64>) -> Option<f64> {
    x.filter(|v| *v > 0.0)
}

fn non_negative<const N: usize>(x: Option<[f64; N]>) -> Option<[f64; N]> {
    x.filter(|v| v.iter().all(|e| *e >= 0.0))
}

/// Parse the `ur:` section body returned by [`split_manifest`]; `first_line`
/// is its line number in the manifest. Missing keys keep
/// [`UrConfig::DEFAULT`].
pub fn parse(body: &str, first_line: usize) -> Result<UrConfig, VendorError> {
    let mut c = UrConfig::DEFAULT;
    let mut gripper_line = first_line;
    for (i, raw) in body.lines().enumerate() {
        let line_no = first_line + 1 + i;
        let line = raw.split('#').next().unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        let err = |kind| VendorError {
            line: line_no,
            kind,
        };
        let (key, value) = line
            .trim()
            .split_once(':')
            .ok_or(err(VendorErrorKind::InvalidValue))?;
        let value = value.trim();
        let ok = match key.trim() {
            "gripper" => {
                gripper_line = line_no;
                c.gripper = match value {
                    "none" => GripperModel::None,
                    "robotiq" => GripperModel::Robotiq,
                    _ => return Err(err(VendorErrorKind::InvalidValue)),
                };
                true
            }
            "controller_freq_hz" => value
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0)
                .map(|v| c.controller_freq_hz = v)
                .is_some(),
            "gripper_open_counts" => value.parse().map(|v| c.gripper_open_counts = v).is_ok(),
            "gripper_closed_counts" => value.parse().map(|v| c.gripper_closed_counts = v).is_ok(),
            "gripper_speed_range" => parse_list(value)
                .map(|v| c.gripper_speed_range = v)
                .is_some(),
            "gripper_force_range" => parse_list(value)
                .map(|v| c.gripper_force_range = v)
                .is_some(),
            "native_filter_tau" => parse_f64(value)
                .filter(|v| *v >= 0.0)
                .map(|v| c.native_filter_tau = v)
                .is_some(),
            "contact_force" => positive(parse_f64(value))
                .map(|v| c.contact_force = v)
                .is_some(),
            "contact_torque" => positive(parse_f64(value))
                .map(|v| c.contact_torque = v)
                .is_some(),
            "safety_force" => positive(parse_f64(value))
                .map(|v| c.safety_force = v)
                .is_some(),
            "safety_torque" => positive(parse_f64(value))
                .map(|v| c.safety_torque = v)
                .is_some(),
            "standstill_eps" => positive(parse_f64(value))
                .map(|v| c.standstill_eps = v)
                .is_some(),
            "servo_gain" => positive(parse_f64(value))
                .map(|v| c.servo_gain = v)
                .is_some(),
            "waypoint_drift_gain" => positive(parse_f64(value))
                .filter(|v| *v <= 1.0)
                .map(|v| c.waypoint_drift_gain = v)
                .is_some(),
            "admittance_mass" => non_negative(parse_list(value))
                .map(|v| c.admittance_mass = v)
                .is_some(),
            "admittance_damping" => non_negative(parse_list(value))
                .map(|v| c.admittance_damping = v)
                .is_some(),
            "yield_mass" => non_negative(parse_list(value))
                .map(|v| c.yield_mass = v)
                .is_some(),
            "yield_damping" => non_negative(parse_list(value))
                .map(|v| c.yield_damping = v)
                .is_some(),
            "test_injection" => parse_bool(value).map(|v| c.test_injection = v).is_some(),
            "disconnect_power_off" => parse_bool(value)
                .map(|v| c.disconnect_power_off = v)
                .is_some(),
            _ => return Err(err(VendorErrorKind::UnknownKey)),
        };
        if !ok {
            return Err(err(VendorErrorKind::InvalidValue));
        }
    }
    let ranges_ok = |r: [f64; 2]| r[0] >= 0.0 && r[1] > r[0];
    if !ranges_ok(c.gripper_speed_range) || !ranges_ok(c.gripper_force_range) {
        return Err(VendorError {
            line: first_line,
            kind: VendorErrorKind::InvalidValue,
        });
    }
    if c.gripper != GripperModel::None && c.gripper_open_counts == c.gripper_closed_counts {
        return Err(VendorError {
            line: gripper_line,
            kind: VendorErrorKind::UncalibratedGripper,
        });
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "driver: x\nlimits:\n  velocity: [1]\nur:\n  gripper: robotiq  # 2F-85\n  gripper_open_counts: 3\n  gripper_closed_counts: 228\n  native_filter_tau: 0.01\n  admittance_mass: [1, 1, 1, 0.1, 0.1, 0.1]\n  test_injection: true\n";

    #[test]
    fn splits_and_parses() {
        let (head, body, line) = split_manifest(TEXT);
        assert_eq!(head, "driver: x\nlimits:\n  velocity: [1]\n");
        assert_eq!(line, 4);
        let c = parse(body, line).unwrap();
        assert_eq!(c.gripper, GripperModel::Robotiq);
        assert_eq!((c.gripper_open_counts, c.gripper_closed_counts), (3, 228));
        assert_eq!(c.native_filter_tau, 0.01);
        assert_eq!(c.admittance_mass[3], 0.1);
        assert!(c.test_injection);
        assert!(!c.disconnect_power_off);
    }

    #[test]
    fn absent_section_is_default() {
        let (head, body, _) = split_manifest("driver: x\n");
        assert_eq!(head, "driver: x\n");
        assert_eq!(parse(body, 1).unwrap(), UrConfig::DEFAULT);
    }

    #[test]
    fn rejects_bad_input() {
        let kind = |b: &str| parse(b, 10).unwrap_err();
        assert_eq!(kind("  nope: 1\n").kind, VendorErrorKind::UnknownKey);
        assert_eq!(kind("  nope: 1\n").line, 11);
        assert_eq!(
            kind("  contact_force: -1\n").kind,
            VendorErrorKind::InvalidValue
        );
        assert_eq!(
            kind("  yield_mass: [1, 2]\n").kind,
            VendorErrorKind::InvalidValue
        );
        assert_eq!(
            kind("  gripper: robotiq\n").kind,
            VendorErrorKind::UncalibratedGripper
        );
    }
}
