//! An arm's saved model: a text file with its per-robot kinematics, TCP,
//! payload and serial number, read from its controller (e.g. dexforge-ur's
//! `tools/fetch_ur_model.py`). A plugin that takes a model file in its config
//! loads it in [`PluginDriver::create`](crate::PluginDriver::create) and in
//! [`PluginDriver::create_math`](crate::PluginDriver::create_math), so the
//! driver's model and the planner's are the same arm from the start.
//!
//! ```toml
//! [identity]
//! serial = "20195599999"        # the arm's serial number
//!
//! [kinematics]                  # standard DH, base -> flange (m, rad)
//! a     = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
//! alpha = [1.5707963267948966, 0.0, 0.0, 1.5707963267948966, -1.5707963267948966, 0.0]
//! d     = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
//! theta = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
//!
//! [tcp]                         # flange -> TCP
//! pose = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0]   # x y z qx qy qz qw
//!
//! [payload]
//! mass = 1.2                    # kg
//! com = [0.0, 0.0, 0.05]        # m, flange frame
//!
//! [info]                        # free-form, not used
//! robot = "UR3e"
//! ```
//!
//! Every section is optional; an absent one leaves the plugin's default.
//! Checking the serial number against the controller is the driver's job.

use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use dexhal::math::{
    ArmDriver, ArmError, ArmMath, CalibrationData, DhConvention, DhRow, KinematicChain, MAX_DOF,
};
use toml::{Table, Value};

/// A parsed model file.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelFile {
    /// The DH chain, with its joint count.
    pub kinematics: Option<(usize, CalibrationData)>,
    /// Flange → TCP: x y z qx qy qz qw.
    pub tcp: Option<[f64; 7]>,
    /// Mass, centre of mass, inertia (row-major about the centre of mass).
    pub payload: Option<(f64, [f64; 3], [f64; 9])>,
    /// The arm's serial number.
    pub serial: Option<String>,
}

fn section<'a>(t: &'a Table, name: &str, keys: &[&str]) -> Result<Option<&'a Table>, String> {
    match t.get(name) {
        None => Ok(None),
        Some(Value::Table(s)) => {
            if let Some(k) = s.keys().find(|k| !keys.contains(&k.as_str())) {
                return Err(format!("[{name}] has an unknown key `{k}`"));
            }
            Ok(Some(s))
        }
        Some(_) => Err(format!("`{name}` must be a [{name}] section")),
    }
}

fn numbers(s: &Table, section: &str, key: &str) -> Result<Vec<f64>, String> {
    let what = || format!("[{section}] {key} must be a list of numbers");
    let Some(Value::Array(a)) = s.get(key) else {
        return Err(what());
    };
    let v: Vec<f64> = a
        .iter()
        .map(|x| match x {
            Value::Float(f) => Some(*f),
            Value::Integer(i) => Some(*i as f64),
            _ => None,
        })
        .collect::<Option<_>>()
        .ok_or_else(what)?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err(format!("[{section}] {key} has a non-finite value"));
    }
    Ok(v)
}

fn fixed<const N: usize>(s: &Table, section: &str, key: &str) -> Result<[f64; N], String> {
    let v = numbers(s, section, key)?;
    v.try_into()
        .map_err(|_| format!("[{section}] {key} needs {N} numbers"))
}

fn chain<const DOF: usize>(rows: &[DhRow]) -> Result<CalibrationData, String> {
    let rows: [DhRow; DOF] = core::array::from_fn(|i| rows[i]);
    let chain = KinematicChain::<DOF>::from_dh(DhConvention::Standard, &rows)
        .map_err(|e| format!("[kinematics] is invalid: {e:?}"))?;
    Ok(CalibrationData::from_chain(&chain))
}

impl ModelFile {
    pub fn parse(text: &str) -> Result<ModelFile, String> {
        let t: Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
        let known = ["identity", "kinematics", "tcp", "payload", "info"];
        if let Some(k) = t.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("unknown section or key `{k}`"));
        }
        let serial = match section(&t, "identity", &["serial"])? {
            None => None,
            Some(s) => match s.get("serial") {
                Some(Value::String(v)) if !v.trim().is_empty() => Some(v.trim().to_string()),
                _ => return Err("[identity] serial must be a non-empty string".into()),
            },
        };
        let kinematics = match section(&t, "kinematics", &["a", "alpha", "d", "theta"])? {
            None => None,
            Some(s) => {
                let [a, alpha, d, theta] =
                    ["a", "alpha", "d", "theta"].map(|k| numbers(s, "kinematics", k));
                let (a, alpha, d, theta) = (a?, alpha?, d?, theta?);
                let n = a.len();
                if n == 0 || n > MAX_DOF || [&alpha, &d, &theta].iter().any(|v| v.len() != n) {
                    return Err(format!(
                        "[kinematics] a, alpha, d and theta need the same length, 1 to {MAX_DOF}"
                    ));
                }
                let rows: Vec<DhRow> =
                    (0..n).map(|i| DhRow::new(a[i], alpha[i], d[i], theta[i])).collect();
                let data = match n {
                    1 => chain::<1>(&rows),
                    2 => chain::<2>(&rows),
                    3 => chain::<3>(&rows),
                    4 => chain::<4>(&rows),
                    5 => chain::<5>(&rows),
                    6 => chain::<6>(&rows),
                    7 => chain::<7>(&rows),
                    8 => chain::<8>(&rows),
                    _ => Err(format!("{n} joints are not supported")),
                }?;
                Some((n, data))
            }
        };
        let tcp = match section(&t, "tcp", &["pose"])? {
            None => None,
            Some(s) => Some(fixed::<7>(s, "tcp", "pose")?),
        };
        let payload = match section(&t, "payload", &["mass", "com", "inertia"])? {
            None => None,
            Some(s) => {
                let mass = match s.get("mass") {
                    Some(Value::Float(m)) => *m,
                    Some(Value::Integer(m)) => *m as f64,
                    _ => return Err("[payload] mass must be a number".into()),
                };
                let inertia = match s.get("inertia") {
                    None => [0.0; 9],
                    Some(_) => fixed::<9>(s, "payload", "inertia")?,
                };
                Some((mass, fixed::<3>(s, "payload", "com")?, inertia))
            }
        };
        Ok(ModelFile {
            kinematics,
            tcp,
            payload,
            serial,
        })
    }

    pub fn load(path: &Path) -> Result<ModelFile, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn check_dof(&self, dof: usize) -> Result<(), ArmError> {
        match self.kinematics {
            Some((n, _)) if n != dof => Err(ArmError::Fault(
                "the model file's [kinematics] has another joint count than the arm",
            )),
            _ => Ok(()),
        }
    }

    /// Install the model in a host-side model.
    pub fn apply_to_math(&self, math: &mut dyn ArmMath) -> Result<(), ArmError> {
        self.check_dof(math.dof())?;
        if let Some((_, cal)) = &self.kinematics {
            math.apply_calibration(cal)?;
        }
        if let Some(pose) = self.tcp {
            math.apply_tcp_offset(pose)?;
        }
        if let Some((mass, com, inertia)) = self.payload {
            math.apply_payload(mass, com, inertia)?;
        }
        Ok(())
    }

    /// Install the model through a driver's setters (before it connects, so
    /// a driver that checks its controller sees the file's values).
    pub fn apply_to_driver<D: ArmDriver + ?Sized>(&self, driver: &mut D) -> Result<(), ArmError> {
        self.check_dof(driver.arm().dof())?;
        if let Some((_, cal)) = &self.kinematics {
            driver.set_calibration(cal)?;
        }
        if let Some(pose) = self.tcp {
            driver.set_tcp_offset(pose)?;
        }
        if let Some((mass, com, inertia)) = self.payload {
            driver.set_payload(mass, com, inertia)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UR5E: &str = r#"
        [identity]
        serial = " 20195599999 "
        [kinematics]
        a     = [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0]
        alpha = [1.5707963267948966, 0.0, 0.0, 1.5707963267948966, -1.5707963267948966, 0.0]
        d     = [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996]
        theta = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        [tcp]
        pose = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0]
        [payload]
        mass = 1.2
        com = [0.0, 0.0, 0.05]
        [info]
        robot = "UR5e"
        anything = 123
    "#;

    #[test]
    fn parses_every_section() {
        let m = ModelFile::parse(UR5E).unwrap();
        assert_eq!(m.kinematics.unwrap().0, 6);
        assert_eq!(m.tcp.unwrap()[2], 0.15);
        assert_eq!(m.payload.unwrap().0, 1.2);
        assert_eq!(m.payload.unwrap().2, [0.0; 9]);
        assert_eq!(m.serial.as_deref(), Some("20195599999"));
        assert_eq!(ModelFile::parse("").unwrap(), ModelFile {
            kinematics: None,
            tcp: None,
            payload: None,
            serial: None
        });
    }

    #[test]
    fn rejects_bad_files() {
        for bad in [
            "[kinematics]\na=[1.0]\nalpha=[0.0]\nd=[]\ntheta=[0.0]\n",
            "[tcp]\npose=[0.0]\n",
            "[tcp]\npose=[0,0,0,0,0,0,1]\nspeed=1\n",
            "speed = 3\n",
            "[identity]\nserial = \" \"\n",
            "[identity]\nserial = 123\n",
            "[payload]\nmass = 1.0\n",
            "[kinematics]\na=[\"x\"]\nalpha=[0.0]\nd=[0.0]\ntheta=[0.0]\n",
        ] {
            assert!(ModelFile::parse(bad).is_err(), "{bad}");
        }
    }
}
