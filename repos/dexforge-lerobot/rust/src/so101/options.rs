//! Load-time options of one physical arm: which port it is on and its calibration file.
//!
//! Nothing here is stored in dexforge. The host passes the values in the plugin's config blob
//! (dexzero: the arm config), as `host=...` is passed to the UR plugin.

use std::string::{String, ToString};

use dexhal::math::ArmError;

use super::feetech::{ServoCalibration, SERVOS};

/// Names of the servos in a LeRobot calibration file, in bus-id order.
const NAMES: [&str; SERVOS] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];

/// Options of [`super::So101Driver`].
#[derive(Clone, Debug, PartialEq)]
pub struct So101Options {
    /// Serial port of the servo bus. Needed by `connect`, not by the model.
    pub port: Option<String>,
    /// The arm's calibration, read from the file `calibration=` names.
    pub calibration: Option<[ServoCalibration; SERVOS]>,
    /// Jaw endpoints (ticks) replacing the manifest's.
    pub gripper_open_counts: Option<i32>,
    pub gripper_closed_counts: Option<i32>,
    /// Largest change of a joint target from one command to the next (rad); a bigger one is refused.
    pub max_step: f64,
    /// Switch the motors off in `disconnect`. The arm has no brakes, so it then drops; by default it
    /// keeps holding.
    pub release_on_disconnect: bool,
}

impl Default for So101Options {
    fn default() -> Self {
        So101Options {
            port: None,
            calibration: None,
            gripper_open_counts: None,
            gripper_closed_counts: None,
            max_step: 10f64.to_radians(),
            release_on_disconnect: false,
        }
    }
}

const BAD: ArmError = ArmError::Fault(
    "so101 config: expected port=…, calibration=…, gripper_open_counts=…, gripper_closed_counts=…, max_step_deg=…, release_on_disconnect=…",
);

impl So101Options {
    /// Parse `key=value` pairs separated by newlines or `;`. An empty blob is the default (model
    /// only). `calibration` is a path to the JSON file `lerobot-calibrate` writes.
    pub fn parse(config: &[u8]) -> Result<So101Options, ArmError> {
        let text = core::str::from_utf8(config).map_err(|_| BAD)?;
        let mut o = So101Options::default();
        for item in text
            .split(['\n', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (k, v) = item.split_once('=').ok_or(BAD)?;
            let v = v.trim();
            match k.trim() {
                "port" if !v.is_empty() => o.port = Some(v.to_string()),
                "calibration" if !v.is_empty() => {
                    let json = std::fs::read_to_string(v)
                        .map_err(|_| ArmError::Fault("so101: cannot read the calibration file"))?;
                    o.calibration = Some(parse_calibration(&json)?);
                }
                "gripper_open_counts" => {
                    o.gripper_open_counts = Some(v.parse().map_err(|_| BAD)?);
                }
                "gripper_closed_counts" => {
                    o.gripper_closed_counts = Some(v.parse().map_err(|_| BAD)?);
                }
                "max_step_deg" => {
                    let deg: f64 = v.parse().map_err(|_| BAD)?;
                    if !(deg > 0.0 && deg <= 45.0) {
                        return Err(BAD);
                    }
                    o.max_step = deg.to_radians();
                }
                "release_on_disconnect" => {
                    o.release_on_disconnect = v.parse().map_err(|_| BAD)?;
                }
                _ => return Err(BAD),
            }
        }
        Ok(o)
    }
}

/// Read a LeRobot calibration file: per servo `id`, `drive_mode`, `homing_offset`, `range_min`,
/// `range_max`.
pub fn parse_calibration(json: &str) -> Result<[ServoCalibration; SERVOS], ArmError> {
    let bad = ArmError::Fault("so101: not a LeRobot SO-101 calibration file");
    let root: serde_json::Value = serde_json::from_str(json).map_err(|_| bad)?;
    let mut out = [ServoCalibration::default(); SERVOS];
    for (i, (name, c)) in NAMES.iter().zip(out.iter_mut()).enumerate() {
        let int = |key: &str| {
            root.get(name)
                .and_then(|m| m.get(key))
                .and_then(|v| v.as_i64())
                .and_then(|v| i32::try_from(v).ok())
                .ok_or(bad)
        };
        *c = ServoCalibration {
            homing_offset: int("homing_offset")?,
            range_min: int("range_min")?,
            range_max: int("range_max")?,
        };
        let range_ok = 0 <= c.range_min && c.range_min < c.range_max && c.range_max <= 4095;
        if int("id")? != i as i32 + 1 || int("drive_mode")? != 0 || !range_ok {
            return Err(bad);
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::format;

    /// A calibration file with the same made-up travel for every servo.
    pub(crate) fn json(range_min: i32, range_max: i32) -> String {
        let mut s = String::from("{");
        for (i, name) in NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            s += &format!(
                "{sep}\"{name}\":{{\"id\":{},\"drive_mode\":0,\"homing_offset\":{},\"range_min\":{range_min},\"range_max\":{range_max}}}",
                i + 1,
                -100 * i as i32,
            );
        }
        s + "}"
    }

    #[test]
    fn calibration_files() {
        let c = parse_calibration(&json(800, 3200)).unwrap();
        assert_eq!((c[0].range_min, c[0].range_max), (800, 3200));
        assert_eq!(c[5].homing_offset, -500);
        assert!(parse_calibration(&json(3200, 800)).is_err());
        assert!(parse_calibration(&json(800, 5000)).is_err());
        assert!(parse_calibration("{}").is_err());
        let inverted = json(800, 3200).replace("\"drive_mode\":0", "\"drive_mode\":1");
        assert!(parse_calibration(&inverted).is_err());
    }

    #[test]
    fn config_blobs() {
        assert_eq!(So101Options::parse(b"").unwrap(), So101Options::default());
        let o = So101Options::parse(
            b"port=/dev/ttyACM0; max_step_deg=5\nrelease_on_disconnect=true;gripper_open_counts=3000",
        )
        .unwrap();
        assert_eq!(o.port.as_deref(), Some("/dev/ttyACM0"));
        assert!((o.max_step.to_degrees() - 5.0).abs() < 1e-12);
        assert!(o.release_on_disconnect);
        assert_eq!(o.gripper_open_counts, Some(3000));
        for bad in [
            &b"bogus"[..],
            b"host=1",
            b"port=",
            b"max_step_deg=nan",
            b"max_step_deg=90",
            b"calibration=/no/such/file",
        ] {
            assert!(So101Options::parse(bad).is_err());
        }
    }
}
