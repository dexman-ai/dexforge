//! The SO-101-specific `so101:` section of the manifest (`no_std`).
//!
//! dexhal's manifest parser rejects unknown keys, so the vendor data lives in a trailing top-level
//! `so101:` section that [`split_manifest`] cuts off before the text reaches
//! [`dexhal::math::ArmManifest::from_text`]. This is the same split the UR driver uses for its
//! `ur:` section (`dexforge-ur`, `ur::vendor`), reduced to what this arm has: the jaw. Everything
//! here is static per manifest (jaw presence, calibrated endpoints, speed and force ranges).

/// Gripper declared by the manifest (presence is static).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GripperModel {
    None,
    /// The SO-101's own jaw: motor 6, a Feetech STS3215 on the arm's bus.
    Jaw,
}

/// Parsed `so101:` section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct So101Config {
    pub gripper: GripperModel,
    /// Calibrated endpoints, in raw servo position ticks.
    pub gripper_open_counts: i32,
    pub gripper_closed_counts: i32,
    /// Speed range mapped to counts 0-255 (m/s).
    pub gripper_speed_range: [f64; 2],
    /// Force range mapped to counts 0-255 (N).
    pub gripper_force_range: [f64; 2],
}

impl So101Config {
    pub const DEFAULT: So101Config = So101Config {
        gripper: GripperModel::None,
        gripper_open_counts: 0,
        gripper_closed_counts: 0,
        gripper_speed_range: [0.005, 0.06],
        gripper_force_range: [2.0, 20.0],
    };
}

impl Default for So101Config {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why the `so101:` section did not parse.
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
    /// The gripper is declared but its endpoints are equal.
    UncalibratedGripper,
}

/// Split manifest text into the dexhal part and the `so101:` section body (empty when absent). The
/// section must be the last top-level key. The third value is the line number of the section header.
pub fn split_manifest(text: &'static str) -> (&'static str, &'static str, usize) {
    let mut offset = 0;
    let mut line_no = 1;
    for line in text.split_inclusive('\n') {
        if line.trim_end() == "so101:" {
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

/// Parse the `so101:` section body returned by [`split_manifest`]; `first_line` is the line number
/// of its header in the manifest. Missing keys keep [`So101Config::DEFAULT`].
pub fn parse(body: &str, first_line: usize) -> Result<So101Config, VendorError> {
    let mut c = So101Config::DEFAULT;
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
                    "jaw" => GripperModel::Jaw,
                    _ => return Err(err(VendorErrorKind::InvalidValue)),
                };
                true
            }
            "gripper_open_counts" => value.parse().map(|v| c.gripper_open_counts = v).is_ok(),
            "gripper_closed_counts" => value.parse().map(|v| c.gripper_closed_counts = v).is_ok(),
            "gripper_speed_range" => parse_list(value)
                .map(|v| c.gripper_speed_range = v)
                .is_some(),
            "gripper_force_range" => parse_list(value)
                .map(|v| c.gripper_force_range = v)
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

    const TEXT: &str = "driver: x\nlimits:\n  velocity: [1]\nso101:\n  gripper: jaw  # the SO-101 jaw\n  gripper_open_counts: 3324\n  gripper_closed_counts: 1900\n  gripper_speed_range: [0.01, 0.05]\n";

    #[test]
    fn splits_and_parses() {
        let (head, body, line) = split_manifest(TEXT);
        assert_eq!(head, "driver: x\nlimits:\n  velocity: [1]\n");
        assert_eq!(line, 4);
        let c = parse(body, line).unwrap();
        assert_eq!(c.gripper, GripperModel::Jaw);
        assert_eq!(
            (c.gripper_open_counts, c.gripper_closed_counts),
            (3324, 1900)
        );
        assert_eq!(c.gripper_speed_range, [0.01, 0.05]);
        assert_eq!(
            c.gripper_force_range,
            So101Config::DEFAULT.gripper_force_range
        );
    }

    #[test]
    fn absent_section_is_default() {
        let (head, body, _) = split_manifest("driver: x\n");
        assert_eq!(head, "driver: x\n");
        assert_eq!(parse(body, 1).unwrap(), So101Config::DEFAULT);
    }

    #[test]
    fn rejects_bad_input() {
        let kind = |b: &str| parse(b, 10).unwrap_err();
        assert_eq!(kind("  nope: 1\n").kind, VendorErrorKind::UnknownKey);
        assert_eq!(kind("  nope: 1\n").line, 11);
        assert_eq!(
            kind("  gripper: robotiq\n").kind,
            VendorErrorKind::InvalidValue
        );
        assert_eq!(
            kind("  gripper_force_range: [1, 2, 3]\n").kind,
            VendorErrorKind::InvalidValue
        );
        // A range that does not increase.
        assert_eq!(
            kind("  gripper_speed_range: [0.05, 0.05]\n").kind,
            VendorErrorKind::InvalidValue
        );
        assert_eq!(
            kind("  gripper: jaw\n").kind,
            VendorErrorKind::UncalibratedGripper
        );
        assert_eq!(kind("  gripper: jaw\n").line, 11);
    }
}
