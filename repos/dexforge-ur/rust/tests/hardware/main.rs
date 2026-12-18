//! Hardware acceptance suite: every motion mode on a real UR arm (URSim works
//! too). Built only with the `hardware` feature:
//!
//! ```text
//! $env:UR_REAL = "192.168.1.10"; cargo ur-hardware [-- --nocapture] [filter]
//! ```
//!
//! - `UR_REAL` is required (no default). URSim tests use `UR_SIM`, so a
//!   real arm's address is never picked up by `cargo ursim`. `UR_MODEL`: `ur5` (UR5e), `ur3e`,
//!   `ur5_robotiq`; detected from the controller (Dashboard `get robot
//!   model`) when unset, and refused when it does not match the controller.
//!   `UR_HW_MIN_Z`: lowest TCP height above the base (m, default 0.10).
//! - The arm is table mounted and free of obstacles within ~10 cm of the
//!   TCP; the speed slider is at 100 %; the controller is in remote control
//!   (or the arm already powered and brakes released).
//! - Each test starts from the arm's current pose and moves relative to it
//!   (≤ 4 cm, ≤ 0.3 rad per joint, ≤ 5 cm/s) along closed paths (squares,
//!   circles, waves), so it ends where it started. Before moving, the whole
//!   path is checked on the host model ([`plan`]): joint-limit margin, elbow,
//!   wrist and shoulder singularities, table clearance. A pose that fails is
//!   refused with the reason; jog the arm to a bent-elbow, tool-down pose.
//! - Each trajectory is recorded (commanded and measured) to
//!   `target/tmp/ur_hardware/<name>.csv` and validated from proprioception
//!   ([`record`]): tracking error at the best-fit latency, closure, velocity
//!   tracking, no faults or overrides.

#[path = "../common/mod.rs"]
mod common;
mod motions;
mod plan;
mod record;

use common::*;
use dexforge_ur_core::ur::UrOptions;
use dexforge_ur_core::{Ur3e, Ur3eDriver, Ur5, Ur5Driver, Ur5RobotiqDriver};
use dexhal::math::{ArmDriver, ArmError, ArmManifest, ArmMath, ArmModel, CoreState};

/// Any UR driver behind one type, chosen by `UR_MODEL`. The kinematics
/// defaults go through [`ArmDriver::arm`].
pub struct Arm(Box<dyn ArmDriver>);

impl ArmDriver for Arm {
    fn manifest(&self) -> &ArmManifest {
        self.0.manifest()
    }
    fn connect(&mut self) -> Result<(), ArmError> {
        self.0.connect()
    }
    fn disconnect(&mut self) -> Result<(), ArmError> {
        self.0.disconnect()
    }
    fn read_states(&mut self, buffer: &mut [f64], deadline: f64) -> Result<usize, ArmError> {
        self.0.read_states(buffer, deadline)
    }
    fn write_command(&mut self, cmd: &[f64]) -> Result<(), ArmError> {
        self.0.write_command(cmd)
    }
    fn arm(&self) -> &dyn ArmMath {
        self.0.arm()
    }
    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        self.0.arm_mut()
    }
    fn clear_faults(&mut self) -> Result<(), ArmError> {
        self.0.clear_faults()
    }
    fn tare_wrench_native(&mut self) -> Result<(), ArmError> {
        self.0.tare_wrench_native()
    }
    fn set_wrench_deadband_native(&mut self, deadband: &[f64; 6]) -> Result<(), ArmError> {
        self.0.set_wrench_deadband_native(deadband)
    }
    fn handle_vendor_command(
        &mut self,
        name: &str,
        payload: &[u8],
        response: &mut [u8],
    ) -> Result<usize, ArmError> {
        self.0.handle_vendor_command(name, payload, response)
    }
}

fn host() -> String {
    std::env::var("UR_REAL")
        .ok()
        .map(|h| h.trim().to_owned())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| {
            let renamed = if std::env::var_os("UR_HOST").is_some() {
                " (UR_HOST was split into UR_REAL and UR_SIM)"
            } else {
                ""
            };
            panic!("set UR_REAL to the arm's address (the hardware suite has no default){renamed}")
        })
}

/// The controller's arm (`get robot model`: `UR3`, `UR5`, …), if the
/// Dashboard answers.
fn controller_model() -> Option<String> {
    use dexforge_ur_core::ur::dashboard::Dashboard;
    let mut d = Dashboard::connect(&host(), std::time::Duration::from_secs(2)).ok()?;
    let r = d.call("get robot model").ok()?;
    Some(r.trim().to_ascii_uppercase()).filter(|r| r.starts_with("UR"))
}

/// `UR_MODEL`, checked against the controller; detected when unset.
fn model() -> String {
    static MODEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    MODEL
        .get_or_init(|| {
            let arm = |m: &str| if m == "ur3e" { "UR3" } else { "UR5" };
            let ctrl = controller_model();
            match (
                std::env::var("UR_MODEL").ok().filter(|m| !m.is_empty()),
                ctrl,
            ) {
                (Some(m), Some(c)) if c != arm(&m) => {
                    panic!("UR_MODEL {m} but the controller reports a {c}: set UR_MODEL to match")
                }
                (Some(m), _) => m,
                (None, Some(c)) if c == "UR3" => "ur3e".into(),
                (None, Some(c)) if c == "UR5" => "ur5".into(),
                (None, c) => panic!(
                    "set UR_MODEL (ur5, ur3e or ur5_robotiq): the controller reports {}",
                    c.as_deref().unwrap_or("no model")
                ),
            }
        })
        .clone()
}

fn limits(model: &str) -> plan::Limits {
    let l = match model {
        "ur3e" => Ur3e::JOINT_LIMITS,
        _ => Ur5::JOINT_LIMITS,
    };
    core::array::from_fn(|k| l[k].unwrap_or((f64::NEG_INFINITY, f64::INFINITY)))
}

fn driver(model: &str, o: UrOptions) -> Arm {
    let clock = dexhal_plugin::perf_counter;
    Arm(match model {
        "ur5" => Box::new(Ur5Driver::new(o, clock).unwrap()),
        "ur3e" => Box::new(Ur3eDriver::new(o, clock).unwrap()),
        "ur5_robotiq" => Box::new(Ur5RobotiqDriver::new(o, clock).unwrap()),
        m => panic!("UR_MODEL {m}: expected ur5, ur3e or ur5_robotiq"),
    })
}

/// A connected arm, its start state and the model's joint limits. Tests take
/// turns; dropping it stops the arm and disconnects.
pub struct Session {
    pub rig: Rig<Arm>,
    pub start: CoreState,
    pub limits: plan::Limits,
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl Session {
    /// `waypoint_hz`: run the kernel side below the controller rate
    /// (waypoint mode); commands are then written every 500 / hz ticks.
    pub fn open(waypoint_hz: Option<u32>) -> Session {
        static ARM: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let serial = ARM.lock().unwrap_or_else(|e| e.into_inner());
        let model = model();
        let mut o = UrOptions::new(&host());
        o.control_freq_hz = waypoint_hz;
        let mut rig = Rig::new(driver(&model, o));
        if let Some(hz) = waypoint_hz {
            rig.every = (500 / hz).max(1);
        }
        rig.d.connect().expect("connect");
        let start = rig.idle(0.3);
        assert_eq!(start.fault_code, 0.0, "fault after connect");
        assert!(
            start.speed_scaling > 0.99,
            "speed scaling {:.2}: set the speed slider to 100 %",
            start.speed_scaling
        );
        let limits = limits(&model);
        let q0: [f64; 6] = core::array::from_fn(|k| start.q[k]);
        if let Err(e) = plan::check_q(&rig.d, &limits, &q0) {
            panic!("start pose refused: {e}; jog the arm to a bent-elbow, tool-down pose")
        }
        Session {
            rig,
            start,
            limits,
            _serial: serial,
        }
    }

    pub fn q0(&self) -> [f64; 6] {
        core::array::from_fn(|k| self.start.q[k])
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.rig.idle(0.2);
        let _ = self.rig.d.disconnect();
    }
}
