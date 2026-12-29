//! `ArmDriver` (hardware I/O) of the five-joint SO-ARM101.
//!
//! The arm is six Feetech STS3215 servos on one serial bus: the five joints, and the jaw as motor 6.
//! [`super::feetech`] is their protocol, `bus.rs` the serial port. Each command is followed by a
//! state request on the same write, answered in time for the next cycle's `read_states`.
//!
//! `connect` checks the servos against the arm's calibration file and leaves the arm holding where
//! it is. It never writes the servos' EEPROM: calibration and motor settings are LeRobot's
//! (`lerobot-calibrate`, `SO101Follower.configure`), and a servo that lacks them is refused.
//!
//! The servos have no command watchdog and the arm has no brakes. If commands stop, it holds the
//! last target. `Idle` holds the arm where it is: a joint still on its way to the last target is
//! given its measured position (it then settles by its static error under gravity, about 3°); a
//! joint at rest keeps its target, so it does not drop.
//!
//! `write_command` never waits. While the servos' replies to the last state request may still be
//! on the wire (about 5 ms after it) it refuses with [`bus::BUSY`]; send the command again.
//!
//! The jaw follows the UR driver's gripper format: the manifest declares it (`sensing.gripper`,
//! `gripper.max_width` / `max_force`, and the `so101:` section of [`super::vendor`]) and
//! [`GripperScale`] converts `gripper_target_width` / speed / force to the servo's goal position,
//! goal velocity and torque limit. Closing on an object is a width target with a capped force: the
//! servo stalls on the object and keeps pressing with that force. `gripper_has_object` is not
//! reported.

use dexhal::math::{Arm, ArmDriver, ArmError, ArmManifest, ArmMath, ManifestError};

use super::arm::{So101, DOF, MAX_SOLUTIONS};
use super::convert::GripperScale;
use super::vendor::{self, GripperModel, So101Config};
#[cfg(feature = "std")]
use super::{
    bus::{self, Bus, Sample},
    feetech::{reg, u16_at, Outgoing, ServoCalibration, JAW, MODEL_STS3215, SERVOS},
    options::So101Options,
};
#[cfg(feature = "std")]
use dexhal::math::{
    fault_code, robot_mode, ActiveMode, CoreCommandView, CoreStateViewMut, HostClock,
};

/// Driver manifest: the dexhal keys followed by the `so101:` section.
pub const MANIFEST: &str = include_str!("../../manifest.yaml");

/// Why the manifest did not parse, or does not describe a consistent jaw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InitError {
    Manifest(ManifestError),
    Vendor(vendor::VendorError),
    /// The dexhal part and the `so101:` section disagree about the jaw.
    Options(&'static str),
}

/// Parse a manifest text: the dexhal part and the `so101:` section, and check that they agree.
fn parse_text(text: &'static str) -> Result<(ArmManifest, So101Config), InitError> {
    let (head, body, line) = vendor::split_manifest(text);
    let manifest =
        ArmManifest::from_text::<So101, DOF, MAX_SOLUTIONS>(head).map_err(InitError::Manifest)?;
    let config = vendor::parse(body, line).map_err(InitError::Vendor)?;
    let declared = config.gripper != GripperModel::None;
    if declared != manifest.has_integrated_gripper {
        return Err(InitError::Options(
            "so101.gripper and sensing.gripper must agree",
        ));
    }
    if declared && !(manifest.gripper_max_width.is_finite() && manifest.gripper_max_width > 0.0) {
        return Err(InitError::Options(
            "a declared jaw needs gripper.max_width in the dexhal part",
        ));
    }
    Ok((manifest, config))
}

/// The jaw closes no further than this fraction of its measured travel from either end, so an empty
/// jaw does not press on its stops.
#[cfg(feature = "std")]
const JAW_INSET: f64 = 0.02;
/// Torque limits (0.1 % of the motor's maximum) that the ends of the jaw's force range map to. The
/// upper one, and the two protections below, are what LeRobot allows this motor.
#[cfg(feature = "std")]
const JAW_TORQUE: [i32; 2] = [100, 500];
#[cfg(feature = "std")]
const JAW_PROTECTION_CURRENT: u16 = 250;
#[cfg(feature = "std")]
const JAW_OVERLOAD_TORQUE: u8 = 25;
/// Acceleration register of the joints (LeRobot's value: the reference sets the pace, not the servo).
#[cfg(feature = "std")]
const ACCELERATION: u8 = 254;
/// A joint moving faster than this (rad/s), or this far from its target (rad), is still on its way
/// when `Idle` comes: it holds where it is measured. Below both it is at rest, and what is left is
/// its static error.
#[cfg(feature = "std")]
const HOLD_SPEED: f64 = 0.05;
#[cfg(feature = "std")]
const HOLD_BAND: f64 = 5.0 * core::f64::consts::PI / 180.0;
/// Oldest sample (s) `Idle` sets its hold from. With none as new, the servos keep their last goals
/// (a stale position could be behind the arm) and the next `Idle` tries again.
#[cfg(feature = "std")]
const HOLD_AGE: f64 = 0.1;
/// How far outside its measured travel a joint may stand at `connect` (ticks). The servo clamps its
/// goal to that travel, so enabling further out would make it move.
#[cfg(feature = "std")]
const TRAVEL_SLACK: i32 = 20;

/// Clock of a driver built without a host ([`So101Driver::new`]).
#[cfg(feature = "std")]
extern "C" fn process_clock() -> f64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

/// The open connection.
#[cfg(feature = "std")]
struct Link {
    bus: Bus,
    calibration: [ServoCalibration; SERVOS],
    /// Last joint target sent (rad).
    goal: [f64; DOF],
    jaw: Option<GripperScale>,
    /// The newest sample read.
    last: Option<Sample>,
    /// `Idle` has set its hold; it is not moved again until another mode is commanded.
    holding: bool,
}

/// SO-ARM101 hardware driver.
pub struct So101Driver {
    manifest: ArmManifest,
    vendor: So101Config,
    arm: Arm<So101, DOF, MAX_SOLUTIONS>,
    #[cfg(feature = "std")]
    options: So101Options,
    #[cfg(feature = "std")]
    clock: HostClock,
    #[cfg(feature = "std")]
    link: Option<Link>,
}

impl So101Driver {
    /// Parse [`MANIFEST`] (the dexhal part and the `so101:` section).
    pub fn parse_manifest() -> Result<(ArmManifest, So101Config), InitError> {
        parse_text(MANIFEST)
    }

    /// Build the driver from [`MANIFEST`], for one physical arm.
    #[cfg(feature = "std")]
    pub fn with_options(options: So101Options, clock: HostClock) -> Result<Self, InitError> {
        let mut driver = Self::new()?;
        driver.options = options;
        driver.clock = clock;
        Ok(driver)
    }

    /// Build the driver from [`MANIFEST`], without a port: model only.
    pub fn new() -> Result<Self, InitError> {
        let (manifest, vendor) = Self::parse_manifest()?;
        Ok(Self {
            manifest,
            vendor,
            arm: Arm::new(),
            #[cfg(feature = "std")]
            options: So101Options::default(),
            #[cfg(feature = "std")]
            clock: process_clock,
            #[cfg(feature = "std")]
            link: None,
        })
    }

    /// The parsed `so101:` section.
    pub fn vendor(&self) -> &So101Config {
        &self.vendor
    }

    /// Whether the manifest declares the jaw.
    pub fn has_gripper(&self) -> bool {
        self.vendor.gripper != GripperModel::None
    }

    /// The conversion of the jaw's width, speed and force to servo counts, for the given endpoints
    /// (the manifest's, or measured ones). `None` without a jaw or with equal endpoints.
    pub fn gripper_scale(&self, open: i32, closed: i32) -> Option<GripperScale> {
        let scale = GripperScale {
            open,
            closed,
            max_width: self.manifest.gripper_max_width,
            speed_range: self.vendor.gripper_speed_range,
            force_range: self.vendor.gripper_force_range,
        };
        (self.has_gripper() && scale.calibrated()).then_some(scale)
    }

    /// [`Self::gripper_scale`] at the manifest's calibrated endpoints.
    pub fn default_gripper_scale(&self) -> Option<GripperScale> {
        self.gripper_scale(
            self.vendor.gripper_open_counts,
            self.vendor.gripper_closed_counts,
        )
    }
}

#[cfg(feature = "std")]
impl So101Driver {
    /// The jaw's scale on this arm: the endpoints of the options, else of the calibration's travel.
    fn calibrated_jaw(&self, calibration: &ServoCalibration) -> Option<GripperScale> {
        let inset = (JAW_INSET * (calibration.range_max - calibration.range_min) as f64) as i32;
        self.gripper_scale(
            self.options
                .gripper_open_counts
                .unwrap_or(calibration.range_max - inset),
            self.options
                .gripper_closed_counts
                .unwrap_or(calibration.range_min + inset),
        )
    }

    /// Check the servos, then hold the present pose with the torque on.
    fn connect_port(&mut self, port: std::boxed::Box<dyn bus::Port>) -> Result<(), ArmError> {
        let calibration = self
            .options
            .calibration
            .ok_or(ArmError::Fault("so101: no calibration= in the config"))?;
        // A declared jaw needs two distinct endpoints within its travel, else it would ignore its
        // commands (or be driven off its scale). Checked before the bus is touched.
        let jaw = self.calibrated_jaw(&calibration[JAW]);
        if self.has_gripper() {
            let travel = calibration[JAW].range_min..=calibration[JAW].range_max;
            if !jaw.is_some_and(|j| travel.contains(&j.open) && travel.contains(&j.closed)) {
                return Err(ArmError::Fault(
                    "so101: the jaw's open and closed counts must differ and lie within its calibrated travel",
                ));
            }
        }
        let mut bus = Bus::new(port, self.clock)?;
        check_servos(&mut bus, &calibration)?;

        // Goal := present before any torque, so nothing jumps to a stale goal. A jaw that is already
        // on keeps its goal, and with it whatever it is holding.
        let torque = bus.read(reg::TORQUE_ENABLE, 1)?;
        let present = bus
            .read(reg::PRESENT_POSITION, 2)?
            .map(|b| super::feetech::signed(u16_at(&b, 0), 15));
        let jaw_on = torque[JAW][0] == 1;
        let mut goal = [0.0; DOF];
        let mut rows = [[0u8; 7]; DOF];
        for i in 0..DOF {
            let c = &calibration[i];
            let travel = c.range_min - TRAVEL_SLACK..=c.range_max + TRAVEL_SLACK;
            if !travel.contains(&present[i]) {
                return Err(ArmError::Fault(
                    "so101: a joint is outside its calibrated travel; move it back by hand",
                ));
            }
            let ticks = present[i].clamp(c.range_min, c.range_max);
            goal[i] = c.to_rad(ticks);
            // Acceleration, goal position, goal time 0, goal velocity 0 (no cap).
            let t = ticks.to_le_bytes();
            rows[i] = [ACCELERATION, t[0], t[1], 0, 0, 0, 0];
        }
        let mut out = Outgoing::new();
        out.sync_write(reg::ACCELERATION, 0, &rows);
        if !jaw_on {
            let t = present[JAW].clamp(0, 4095).to_le_bytes();
            out.sync_write(reg::GOAL_POSITION, JAW, &[[t[0], t[1]]]);
        }
        bus.send(&out)?;
        // Sync writes are not acknowledged: read the goals back before relying on them.
        let goals = bus.read(reg::GOAL_POSITION, 2)?;
        for i in 0..SERVOS {
            let expected = match i {
                JAW if jaw_on => continue,
                JAW => present[JAW].clamp(0, 4095) as u16,
                _ => u16_at(&rows[i], 1),
            };
            if u16_at(&goals[i], 0) != expected {
                return Err(ArmError::Fault("so101: a servo did not take its goal"));
            }
        }
        let mut out = Outgoing::new();
        bus.send(out.sync_write(reg::TORQUE_ENABLE, 0, &[[1u8]; SERVOS]))?;
        if bus.read(reg::TORQUE_ENABLE, 1)?.iter().any(|b| b[0] != 1) {
            return Err(ArmError::Fault("so101: a servo did not enable its torque"));
        }

        // The first sample, in before the first command (which may not meet its replies).
        bus.send_and_request(&mut Outgoing::new())?;
        bus.settle()?;
        self.link = Some(Link {
            jaw,
            bus,
            calibration,
            goal,
            last: None,
            holding: false,
        });
        Ok(())
    }

    fn write_state(&self, sample: Option<&Sample>, buffer: &mut [f64]) -> Result<(), ArmError> {
        let mut state = CoreStateViewMut::new(buffer)?;
        state.clear();
        state.tail().fill(f64::NAN);
        let (Some(link), Some(sample)) = (&self.link, sample) else {
            *state.fault_code() = fault_code::COMMUNICATION_LOST;
            return Ok(());
        };
        let mut fault = fault_code::NONE;
        for (i, (s, c)) in sample.servos.iter().zip(&link.calibration).enumerate() {
            if i < DOF {
                state.q()[i] = c.to_rad(s.position);
                state.qd()[i] = s.velocity as f64 * super::feetech::RAD_PER_TICK;
                // A joint whose servo reports a fault may have dropped its torque. The jaw's faults
                // (it overloads by gripping) are in the aux fields only.
                if s.status != 0 {
                    fault = fault_code::FAULT;
                }
            }
            let tail = state.tail();
            tail[i] = s.temperature;
            tail[SERVOS + i] = s.status as f64;
            tail[2 * SERVOS + i] = s.current;
            tail[3 * SERVOS + i] = s.load;
        }
        if let Some(jaw) = &link.jaw {
            *state.gripper_width() = jaw.counts_to_width(sample.servos[JAW].position);
        }
        *state.fault_code() = fault;
        *state.robot_mode() = robot_mode::ENABLED;
        *state.receive_time() = sample.time;
        Ok(())
    }
}

/// Refuse servos that are not the calibrated, configured arm. Reads only.
#[cfg(feature = "std")]
fn check_servos(bus: &mut Bus, calibration: &[ServoCalibration; SERVOS]) -> Result<(), ArmError> {
    let models = bus.read(reg::MODEL_NUMBER, 2)?;
    if models.iter().any(|b| u16_at(b, 0) != MODEL_STS3215) {
        return Err(ArmError::Fault("so101: a servo is not an STS3215"));
    }
    let limits = bus.read(reg::POSITION_LIMITS, 4)?;
    let homing = bus.read(reg::HOMING_OFFSET, 3)?;
    let phase = bus.read(reg::PHASE, 1)?;
    for (i, c) in calibration.iter().enumerate() {
        let stored = ServoCalibration {
            homing_offset: super::feetech::signed(u16_at(&homing[i], 0), 11),
            range_min: u16_at(&limits[i], 0) as i32,
            range_max: u16_at(&limits[i], 2) as i32,
        };
        if stored != *c {
            return Err(ArmError::Fault(
                "so101: the calibration file is not the one stored in the servos",
            ));
        }
        // Position mode, and positions reported within one turn.
        if homing[i][2] != 0 || phase[i][0] & 0x10 != 0 {
            return Err(ArmError::Fault(
                "so101: a servo is not configured; connect once with LeRobot",
            ));
        }
    }
    let torque = bus.read(reg::MAX_TORQUE_LIMIT, 2)?;
    let current = bus.read(reg::PROTECTION_CURRENT, 2)?;
    let overload = bus.read(reg::OVERLOAD_TORQUE, 1)?;
    if u16_at(&torque[JAW], 0) as i32 > JAW_TORQUE[1]
        || u16_at(&current[JAW], 0) > JAW_PROTECTION_CURRENT
        || overload[JAW][0] > JAW_OVERLOAD_TORQUE
    {
        return Err(ArmError::Fault(
            "so101: the jaw has no burn-out protection; connect once with LeRobot",
        ));
    }
    Ok(())
}

/// Goal position, goal time, goal velocity and torque limit of a jaw command; `None`: hold.
#[cfg(feature = "std")]
fn jaw_row(jaw: &GripperScale, cmd: &CoreCommandView) -> Option<[u8; 8]> {
    let [ticks, _, force] = jaw.command(
        cmd.gripper_target_width(),
        cmd.gripper_target_speed(),
        cmd.gripper_max_force(),
    )?;
    let [slow, fast] = jaw.speed_range;
    let speed = match cmd.gripper_target_speed() {
        v if v.is_finite() => v.clamp(slow, fast),
        _ => 0.5 * (slow + fast),
    };
    // The servo's velocity unit is ticks per second; 0 would mean "no cap".
    let ticks_per_m = (jaw.open - jaw.closed).abs() as f64 / jaw.max_width;
    let velocity = (libm::round(speed * ticks_per_m) as i32).clamp(1, 4095);
    let torque = JAW_TORQUE[0] + force * (JAW_TORQUE[1] - JAW_TORQUE[0]) / 255;
    let (p, v, t) = (
        ticks.clamp(0, 4095).to_le_bytes(),
        velocity.to_le_bytes(),
        torque.to_le_bytes(),
    );
    Some([p[0], p[1], 0, 0, v[0], v[1], t[0], t[1]])
}

#[cfg(feature = "std")]
impl ArmDriver for So101Driver {
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        self.link = None;
        let port = self
            .options
            .port
            .as_deref()
            .ok_or(ArmError::Fault("so101: no port= in the config"))?;
        let port = bus::open(port)?;
        self.connect_port(port)
    }

    /// Closes the port. The arm keeps holding unless `release_on_disconnect` is set: it has no
    /// brakes, so without torque it drops.
    fn disconnect(&mut self) -> Result<(), ArmError> {
        let Some(mut link) = self.link.take() else {
            return Ok(());
        };
        if self.options.release_on_disconnect {
            link.bus.settle()?;
            let mut out = Outgoing::new();
            link.bus
                .send(out.sync_write(reg::TORQUE_ENABLE, 0, &[[0u8]; SERVOS]))?;
            if link
                .bus
                .read(reg::TORQUE_ENABLE, 1)?
                .iter()
                .any(|b| b[0] != 0)
            {
                return Err(ArmError::Fault("so101: a servo kept its torque on"));
            }
        }
        Ok(())
    }

    fn read_states(&mut self, buffer: &mut [f64], deadline: f64) -> Result<usize, ArmError> {
        let len = self.manifest.state_len();
        let record = buffer.get_mut(..len).ok_or(ArmError::BufferTooSmall)?;
        let mut waited = false;
        loop {
            let Some(link) = self.link.as_mut() else {
                self.write_state(None, record)?;
                return Ok(1);
            };
            let wait = (deadline - link.bus.now()).max(0.0);
            waited |= wait > 0.0;
            // Nothing on its way (no command since the last sample, or it was lost): ask, if the
            // caller waits for it or sends no commands (those ask with each one).
            if link.bus.is_idle() && (wait > 0.0 || !link.bus.streaming()) {
                link.bus.send_and_request(&mut Outgoing::new())?;
            }
            link.bus.poll(wait)?;
            if let Some(sample) = link.bus.take_sample() {
                link.last = Some(sample);
                self.write_state(Some(&sample), record)?;
                return Ok(1);
            }
            if link.bus.take_loss_report() {
                self.write_state(None, record)?;
                return Ok(1);
            }
            if wait == 0.0 {
                return if waited {
                    Err(ArmError::Timeout)
                } else {
                    Ok(0)
                };
            }
        }
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        let cmd = CoreCommandView::new(cmd_buffer)?;
        let max_step = self.options.max_step;
        let link = self
            .link
            .as_mut()
            .ok_or(ArmError::Fault("so101: not connected"))?;
        let mut out = Outgoing::new();
        let mut goal = link.goal;
        let holding = match cmd.active_mode() {
            // Hold where the arm is, once: later `Idle` commands keep that hold.
            Some(ActiveMode::Idle) if link.holding => true,
            Some(ActiveMode::Idle) => {
                let now = link.bus.now();
                let fresh = link.last.filter(|s| now - s.time <= HOLD_AGE);
                if let Some(sample) = &fresh {
                    let mut rows = [[0u8; 2]; DOF];
                    for i in 0..DOF {
                        let (c, s) = (&link.calibration[i], &sample.servos[i]);
                        let moving = (s.velocity as f64 * super::feetech::RAD_PER_TICK).abs()
                            > HOLD_SPEED
                            || (link.goal[i] - c.to_rad(s.position)).abs() > HOLD_BAND;
                        let ticks = if moving {
                            s.position.clamp(c.range_min, c.range_max)
                        } else {
                            c.to_ticks(link.goal[i])
                        };
                        goal[i] = c.to_rad(ticks);
                        let t = ticks.to_le_bytes();
                        rows[i] = [t[0], t[1]];
                    }
                    out.sync_write(reg::GOAL_POSITION, 0, &rows);
                }
                fresh.is_some()
            }
            Some(ActiveMode::JointPos) => {
                let mut rows = [[0u8; 2]; DOF];
                for i in 0..DOF {
                    let q = cmd.target_q()[i];
                    if !q.is_finite() || (q - link.goal[i]).abs() > max_step {
                        return Err(ArmError::Fault(
                            "so101: joint target jumps by more than max_step_deg (or is not finite)",
                        ));
                    }
                    let ticks = link.calibration[i].to_ticks(q);
                    goal[i] = link.calibration[i].to_rad(ticks);
                    let t = ticks.to_le_bytes();
                    rows[i] = [t[0], t[1]];
                }
                out.sync_write(reg::GOAL_POSITION, 0, &rows);
                false
            }
            Some(_) => return Err(ArmError::NotSupported),
            None => return Err(ArmError::Fault("so101: unknown control_mode")),
        };
        if let Some(row) = link.jaw.as_ref().and_then(|jaw| jaw_row(jaw, &cmd)) {
            out.sync_write(reg::GOAL_POSITION, JAW, &[row]);
        }
        link.bus.send_command(&mut out)?;
        link.goal = goal;
        link.holding = holding;
        Ok(())
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }
}

/// Without `std` there is no serial port: the model and manifest only.
#[cfg(not(feature = "std"))]
impl ArmDriver for So101Driver {
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        Err(ArmError::NotSupported)
    }

    fn disconnect(&mut self) -> Result<(), ArmError> {
        Err(ArmError::NotSupported)
    }

    fn read_states(&mut self, buffer: &mut [f64], _deadline: f64) -> Result<usize, ArmError> {
        if buffer.len() < self.manifest.state_len() {
            return Err(ArmError::BufferTooSmall);
        }
        Err(ArmError::NotSupported)
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        Err(ArmError::NotSupported)
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }
}

/// Run-time loading: `plugins/so101` exports this driver from a `cdylib`
/// (`dexhal_plugin::export_plugin!`). The config blob is parsed by [`So101Options::parse`].
#[cfg(feature = "plugin")]
impl dexhal_plugin::PluginDriver for So101Driver {
    fn create(config: &[u8], clock: HostClock) -> Result<Self, ArmError> {
        Self::with_options(So101Options::parse(config)?, clock)
            .map_err(|_| ArmError::Fault("so101 manifest is invalid"))
    }

    fn create_math(config: &[u8]) -> Result<std::boxed::Box<dyn ArmMath>, ArmError> {
        So101Options::parse(config)?; // refuse a bad blob here too
        Ok(std::boxed::Box::new(Arm::<So101, DOF, MAX_SOLUTIONS>::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexhal::math::ArmModel;

    #[test]
    fn manifest_is_valid_for_the_model() {
        let driver = So101Driver::new().expect("manifest.yaml parses");
        assert_eq!(
            driver.manifest().name,
            <So101 as ArmModel<DOF, MAX_SOLUTIONS>>::NAME
        );
        assert_eq!(driver.arm().dof(), DOF);
    }

    #[test]
    fn the_manifest_declares_the_jaw_and_its_scale() {
        let driver = So101Driver::new().unwrap();
        assert!(driver.has_gripper());
        assert!(driver.manifest().has_integrated_gripper);
        assert_eq!(driver.vendor().gripper, GripperModel::Jaw);
        let scale = driver.default_gripper_scale().expect("calibrated jaw");
        // The scale carries the manifest's width and the section's endpoints, closing down the scale.
        assert_eq!(scale.max_width, driver.manifest().gripper_max_width);
        assert!(scale.closed < scale.open);
        assert_eq!(scale.width_to_counts(scale.max_width), scale.open);
        assert_eq!(scale.width_to_counts(0.0), scale.closed);
        assert!((scale.counts_to_width(scale.open) - scale.max_width).abs() < 1e-12);
        // The jaw's position, speed and force live in the contract's own gripper fields.
        assert!(driver.manifest().gripper_max_force > 0.0);
    }

    #[test]
    fn the_scale_takes_measured_endpoints_and_refuses_equal_ones() {
        let driver = So101Driver::new().unwrap();
        let s = driver.gripper_scale(3000, 2000).unwrap();
        assert_eq!((s.open, s.closed), (3000, 2000));
        assert_eq!(s.max_width, driver.manifest().gripper_max_width);
        assert!(driver.gripper_scale(2500, 2500).is_none());
    }

    #[test]
    fn the_jaw_does_not_change_the_arm() {
        // Five joints, one per command and state slot, jaw or not.
        let driver = So101Driver::new().unwrap();
        assert_eq!(driver.manifest().active_dof_count as usize, DOF);
        assert_eq!(driver.arm().dof(), DOF);
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_two_halves_of_the_manifest_must_agree() {
        // Boxed and leaked: `from_text` wants 'static text, and a test may leak.
        let leak =
            |s: std::string::String| -> &'static str { std::boxed::Box::leak(s.into_boxed_str()) };
        // A jaw in the vendor section without `sensing.gripper`.
        let no_sensing = leak(MANIFEST.replace("  gripper: true ", "  gripper: false"));
        assert!(matches!(parse_text(no_sensing), Err(InitError::Options(_))));
        // `sensing.gripper` without a jaw in the vendor section.
        let no_jaw = leak(MANIFEST.replace("  gripper: jaw ", "  gripper: none"));
        assert!(matches!(parse_text(no_jaw), Err(InitError::Options(_))));
        // A jaw without a width.
        let no_width = leak(MANIFEST.replace("  max_width: 0.07", "  #max_width: 0.07"));
        assert!(matches!(parse_text(no_width), Err(InitError::Options(_))));
        // Equal endpoints surface the vendor error.
        let flat =
            leak(MANIFEST.replace("gripper_closed_counts: 1900", "gripper_closed_counts: 3324"));
        assert!(matches!(
            parse_text(flat),
            Err(InitError::Vendor(vendor::VendorError {
                kind: vendor::VendorErrorKind::UncalibratedGripper,
                ..
            }))
        ));
        // No `so101:` section and no sensing flag: an arm without the jaw is still a valid manifest.
        let bare = leak(
            MANIFEST
                .replace("  gripper: true ", "  gripper: false")
                .replace("  gripper: jaw ", "  gripper: none"),
        );
        let (m, v) = parse_text(bare).expect("the jaw is optional");
        assert!(!m.has_integrated_gripper);
        assert_eq!(v.gripper, GripperModel::None);
    }
}

/// The whole driver against simulated servos: register files behind a [`bus::Port`].
#[cfg(all(test, feature = "std"))]
mod bus_tests {
    use super::super::options::{parse_calibration, tests::json};
    use super::*;
    use dexhal::math::{CoreCommand, CoreState};
    use std::boxed::Box;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::vec::Vec;
    use std::{io, vec};

    struct Chain {
        regs: [[u8; 128]; SERVOS],
        /// Reply bytes, each with the host time it is off the wire.
        replies: VecDeque<(u8, f64)>,
        /// Servo that does not answer.
        mute: Option<usize>,
        unplugged: bool,
        /// Goals in force at the moment the torque came on.
        goals_at_enable: Vec<u16>,
        /// Sends while replies were still on the wire (a collision on the real bus).
        collisions: usize,
        /// Host time the last replies are off the wire: 10 µs a byte at 1 Mbaud.
        wire_until: f64,
    }

    #[derive(Clone)]
    struct Sim(Arc<Mutex<Chain>>);

    fn put(r: &mut [u8; 128], at: u8, v: u16) {
        r[at as usize..at as usize + 2].copy_from_slice(&v.to_le_bytes());
    }

    impl Sim {
        fn new() -> Sim {
            let mut regs = [[0u8; 128]; SERVOS];
            for (i, r) in regs.iter_mut().enumerate() {
                put(r, reg::MODEL_NUMBER, 777);
                put(r, reg::POSITION_LIMITS, 800);
                put(r, reg::POSITION_LIMITS + 2, 3200);
                let homing = if i == 0 { 0 } else { 0x800 | (100 * i as u16) };
                put(r, reg::HOMING_OFFSET, homing);
                put(r, reg::MAX_TORQUE_LIMIT, if i == JAW { 500 } else { 1000 });
                put(r, reg::PROTECTION_CURRENT, 250);
                r[reg::OVERLOAD_TORQUE as usize] = 25;
                put(r, reg::PRESENT_POSITION, 2000 + 10 * i as u16);
                r[63] = 30;
            }
            Sim(Arc::new(Mutex::new(Chain {
                regs,
                replies: VecDeque::new(),
                mute: None,
                unplugged: false,
                goals_at_enable: vec![],
                collisions: 0,
                wire_until: 0.0,
            })))
        }

        fn chain(&self) -> std::sync::MutexGuard<'_, Chain> {
            self.0.lock().unwrap()
        }

        fn word(&self, servo: usize, at: u8) -> u16 {
            u16_at(&self.chain().regs[servo], at as usize)
        }
    }

    impl bus::Port for Sim {
        fn send(&mut self, mut b: &[u8]) -> io::Result<()> {
            let mut c = self.chain();
            if c.unplugged {
                return Err(io::ErrorKind::NotConnected.into());
            }
            let now = process_clock();
            c.collisions += usize::from(!b.is_empty() && now < c.wire_until);
            while !b.is_empty() {
                assert_eq!(b[..3], [0xFF, 0xFF, 0xFE]);
                let end = 4 + b[3] as usize;
                let sum = b[2..end - 1].iter().fold(0u8, |s, x| s.wrapping_add(*x));
                assert_eq!(!sum, b[end - 1]);
                let (addr, len) = (b[5] as usize, b[6] as usize);
                let body = &b[7..end - 1];
                if b[4] == 0x82 {
                    for id in body {
                        let i = *id as usize - 1;
                        if c.mute == Some(i) {
                            continue;
                        }
                        let mut f = vec![0xFF, 0xFF, *id, len as u8 + 2, 0];
                        f.extend_from_slice(&c.regs[i][addr..addr + len]);
                        let sum = f[2..].iter().fold(0u8, |s, x| s.wrapping_add(*x));
                        f.push(!sum);
                        let mut t = c.wire_until.max(now);
                        for x in f {
                            t += 10e-6;
                            c.replies.push_back((x, t));
                        }
                        c.wire_until = t;
                    }
                } else {
                    assert!(addr >= 40, "the driver never writes the EEPROM");
                    if addr == reg::TORQUE_ENABLE as usize && body[1] == 1 {
                        c.goals_at_enable = c
                            .regs
                            .iter()
                            .map(|r| u16_at(r, reg::GOAL_POSITION as usize))
                            .collect();
                    }
                    for row in body.chunks(len + 1) {
                        c.regs[row[0] as usize - 1][addr..addr + len].copy_from_slice(&row[1..]);
                    }
                }
                b = &b[end..];
            }
            Ok(())
        }

        fn receive(&mut self, buf: &mut [u8], timeout: std::time::Duration) -> io::Result<usize> {
            let deadline = process_clock() + timeout.as_secs_f64();
            loop {
                let mut c = self.chain();
                if c.unplugged {
                    return Err(io::ErrorKind::NotConnected.into());
                }
                // Bytes off the wire, in pieces of at most 50.
                let now = process_clock();
                let n = c
                    .replies
                    .iter()
                    .take(buf.len().min(50))
                    .take_while(|r| r.1 <= now)
                    .count();
                for x in &mut buf[..n] {
                    *x = c.replies.pop_front().unwrap().0;
                }
                if n > 0 || now >= deadline {
                    return Ok(n);
                }
                let next = c.replies.front().map_or(deadline, |r| r.1.min(deadline));
                drop(c);
                std::thread::sleep(std::time::Duration::from_secs_f64(next - now));
            }
        }

        fn discard_input(&mut self) -> io::Result<()> {
            self.chain().replies.clear();
            Ok(())
        }
    }

    fn driver() -> So101Driver {
        let options = So101Options {
            calibration: Some(parse_calibration(&json(800, 3200)).unwrap()),
            ..So101Options::default()
        };
        So101Driver::with_options(options, process_clock).unwrap()
    }

    fn connected() -> (So101Driver, Sim) {
        let (mut d, sim) = (driver(), Sim::new());
        d.connect_port(Box::new(sim.clone())).unwrap();
        (d, sim)
    }

    fn read(d: &mut So101Driver) -> (CoreState, Vec<f64>) {
        let mut b = vec![0.0; d.manifest().state_len()];
        let deadline = process_clock() + 1.0;
        assert_eq!(d.read_states(&mut b, deadline), Ok(1));
        (
            CoreState::read_from(&b).unwrap(),
            b[CoreState::LEN..].to_vec(),
        )
    }

    fn command(d: &So101Driver, f: impl Fn(&mut CoreCommand)) -> Vec<f64> {
        let mut c = CoreCommand::IDLE;
        f(&mut c);
        let mut b = vec![0.0; d.manifest().command_len()];
        c.write_to(&mut b).unwrap();
        b
    }

    /// Write as a client does: refused while replies are on the wire, sent again just after.
    fn send(d: &mut So101Driver, c: &[f64]) -> Result<(), ArmError> {
        match d.write_command(c) {
            Err(e) if e == bus::BUSY => {
                std::thread::sleep(std::time::Duration::from_secs_f64(bus::REPLY_WINDOW));
                d.write_command(c)
            }
            r => r,
        }
    }

    /// [`send`] joint targets.
    fn go(d: &mut So101Driver, q: [f64; DOF]) -> Result<(), ArmError> {
        let c = joints(d, q);
        send(d, &c)
    }

    fn joints(d: &So101Driver, q: [f64; DOF]) -> Vec<f64> {
        command(d, |c| {
            c.control_mode = ActiveMode::JointPos.code();
            c.target_q[..DOF].copy_from_slice(&q);
        })
    }

    #[test]
    fn connect_holds_the_present_pose_before_enabling() {
        let sim = Sim::new();
        put(&mut sim.chain().regs[2], reg::GOAL_POSITION, 3000); // stale
        let mut d = driver();
        d.connect_port(Box::new(sim.clone())).unwrap();
        assert_eq!(
            sim.chain().goals_at_enable,
            [2000, 2010, 2020, 2030, 2040, 2050]
        );
        assert!(sim.chain().regs.iter().all(|r| r[40] == 1));
    }

    #[test]
    fn connect_leaves_a_gripping_jaw_alone() {
        let sim = Sim::new();
        sim.chain().regs[JAW][40] = 1;
        put(&mut sim.chain().regs[JAW], reg::GOAL_POSITION, 1900);
        driver().connect_port(Box::new(sim.clone())).unwrap();
        assert_eq!(sim.word(JAW, reg::GOAL_POSITION), 1900);
    }

    #[test]
    fn connect_refuses_other_arms_and_unconfigured_servos() {
        type Break = fn(&mut Chain);
        let cases: [Break; 7] = [
            |c| put(&mut c.regs[1], reg::MODEL_NUMBER, 1),
            |c| put(&mut c.regs[1], reg::POSITION_LIMITS, 801),
            |c| put(&mut c.regs[1], reg::HOMING_OFFSET, 100), // the sign counts
            |c| c.regs[3][33] = 1,
            |c| put(&mut c.regs[JAW], reg::MAX_TORQUE_LIMIT, 1000),
            |c| put(&mut c.regs[0], reg::PRESENT_POSITION, 3300),
            |c| c.mute = Some(4),
        ];
        for (n, case) in cases.iter().enumerate() {
            let sim = Sim::new();
            case(&mut sim.chain());
            let mut d = driver();
            assert!(d.connect_port(Box::new(sim.clone())).is_err(), "case {n}");
            assert!(sim.chain().regs.iter().all(|r| r[40] == 0), "case {n}");
        }
    }

    #[test]
    fn states_are_decoded() {
        let (mut d, sim) = connected();
        read(&mut d); // the sample requested by connect
        {
            let mut c = sim.chain();
            put(&mut c.regs[1], reg::PRESENT_POSITION, 2100);
            put(&mut c.regs[1], 58, 0x8000 | 200);
            put(&mut c.regs[JAW], reg::PRESENT_POSITION, 848);
            put(&mut c.regs[JAW], 69, 100);
            c.regs[JAW][65] = 0x20; // the jaw overloads by gripping: not an arm fault
        }
        let (s, aux) = read(&mut d);
        let tick = 2.0 * core::f64::consts::PI / 4095.0;
        assert!((s.q[1] - 100.0 * tick).abs() < 1e-12);
        assert!((s.qd[1] + 200.0 * tick).abs() < 1e-12);
        assert!(s.q[DOF].is_nan() && s.torques[0].is_nan());
        assert_eq!(s.gripper_width, 0.0);
        assert_eq!((s.fault_code, s.robot_mode), (0.0, robot_mode::ENABLED));
        assert!(s.receive_time <= process_clock());
        assert_eq!((aux[0], aux[SERVOS + JAW]), (30.0, 32.0));
        assert!((aux[2 * SERVOS + JAW] - 0.65).abs() < 1e-12);

        sim.chain().regs[2][65] = 0x20;
        assert_eq!(read(&mut d).0.fault_code, fault_code::FAULT);
    }

    #[test]
    fn a_control_loop_gets_one_state_per_cycle_without_blocking() {
        let (mut d, sim) = connected();
        let mut b = vec![0.0; d.manifest().state_len()];
        d.write_command(&joints(&d, [0.0; DOF])).unwrap(); // the stream of commands begins
        let mut got = 0;
        for k in 0..50 {
            std::thread::sleep(std::time::Duration::from_millis(10)); // a 100 Hz cycle
            for _ in 0..4 {
                got += d.read_states(&mut b, 0.0).unwrap(); // one poll takes all 50-byte pieces
            }
            let c = joints(&d, [0.001 * k as f64; DOF]);
            d.write_command(&c).unwrap();
        }
        assert_eq!(got, 50); // the commands ask; the reads add no requests of their own
        assert_eq!(sim.chain().collisions, 0);
        // A second command while the replies may be on the wire is refused at once, not sent.
        let c = joints(&d, [0.049 + 0.005; DOF]);
        let before = sim.word(0, reg::GOAL_POSITION);
        let t = process_clock();
        assert_eq!(d.write_command(&c), Err(bus::BUSY));
        assert!(process_clock() - t < 0.002);
        assert_eq!(sim.word(0, reg::GOAL_POSITION), before);
        // Once they are over it goes out, and the open request stays for the next read.
        std::thread::sleep(std::time::Duration::from_secs_f64(bus::REPLY_WINDOW));
        d.write_command(&c).unwrap();
        assert_ne!(sim.word(0, reg::GOAL_POSITION), before);
        assert_eq!(sim.chain().collisions, 0);
        assert_eq!(d.read_states(&mut b, 0.0), Ok(1));
    }

    #[test]
    fn joint_targets_reach_the_servos_and_jumps_do_not() {
        let (mut d, sim) = connected();
        let step = 5f64.to_radians();
        let c = joints(&d, [step, 0.0, 0.0, 0.0, 0.0]);
        send(&mut d, &c).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2057); // 2000 + 5 deg * 4095 / 360
        for bad in [0.5, f64::NAN, f64::INFINITY] {
            let c = joints(&d, [step, bad, 0.0, 0.0, 0.0]);
            assert!(d.write_command(&c).is_err());
        }
        assert_eq!(sim.word(1, reg::GOAL_POSITION), 2000);
        // Idle holds; the other modes are refused.
        let idle = command(&d, |_| {});
        send(&mut d, &idle).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2057);
        let c = command(&d, |c| c.control_mode = ActiveMode::CartesianPose.code());
        assert_eq!(d.write_command(&c), Err(ArmError::NotSupported));
    }

    #[test]
    fn the_jaw_takes_width_speed_and_force() {
        let (mut d, sim) = connected();
        let c = command(&d, |c| {
            c.gripper_target_width = 0.0;
            c.gripper_target_speed = 0.035;
            c.gripper_max_force = 2.0;
        });
        send(&mut d, &c).unwrap();
        assert_eq!(sim.word(JAW, reg::GOAL_POSITION), 848); // 2 % inside the travel
        assert_eq!(sim.word(JAW, 46), 1152); // half the travel (2304 ticks) per second
        assert_eq!(sim.word(JAW, 48), 100);
        let c = command(&d, |c| {
            c.gripper_target_width = 0.07;
            c.gripper_max_force = 1000.0;
        });
        send(&mut d, &c).unwrap();
        assert_eq!(sim.word(JAW, reg::GOAL_POSITION), 3152);
        assert_eq!(sim.word(JAW, 48), 500); // never above LeRobot's limit
        assert_eq!(sim.word(4, reg::GOAL_POSITION), 2040); // the joints did not move
    }

    #[test]
    fn a_silent_servo_and_an_unplugged_bus_are_reported() {
        let (mut d, sim) = connected();
        read(&mut d);
        sim.chain().mute = Some(3);
        let (s, _) = read(&mut d);
        assert_eq!(s.fault_code, fault_code::COMMUNICATION_LOST);
        assert!(s.q[0].is_nan());
        sim.chain().mute = None;
        assert_eq!(read(&mut d).0.fault_code, 0.0);
        let mut b = vec![0.0; d.manifest().state_len()];
        sim.chain().mute = Some(3);
        let deadline = process_clock() + 0.02;
        assert_eq!(d.read_states(&mut b, deadline), Err(ArmError::Timeout));
        sim.chain().unplugged = true;
        assert!(d.read_states(&mut b, process_clock() + 1.0).is_err());
    }

    /// A 100 Hz client that reads without waiting, then writes.
    fn cycle(d: &mut So101Driver, b: &mut [f64], q: [f64; DOF]) -> (usize, Result<(), ArmError>) {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let n = d.read_states(b, 0.0).unwrap();
        let c = joints(d, q);
        (n, d.write_command(&c))
    }

    #[test]
    fn a_silent_servo_is_reported_to_a_client_that_reads_and_writes_in_turn() {
        let (mut d, sim) = connected();
        let mut b = vec![0.0; d.manifest().state_len()];
        sim.chain().mute = Some(3);
        let mut lost = 0;
        for _ in 0..60 {
            let (n, w) = cycle(&mut d, &mut b, [0.0; DOF]);
            if n == 1 {
                let s = CoreState::read_from(&b).unwrap();
                if s.fault_code == fault_code::COMMUNICATION_LOST {
                    lost += 1;
                }
            }
            // The commands are never held up by the missing replies.
            assert_ne!(w, Err(bus::BUSY));
            w.unwrap();
        }
        assert!(lost > 0, "the silent servo was never reported");
        assert_eq!(sim.chain().collisions, 0);
    }

    #[test]
    fn a_missing_reply_does_not_hold_up_a_command() {
        let (mut d, sim) = connected();
        let mut b = vec![0.0; d.manifest().state_len()];
        sim.chain().mute = Some(3);
        cycle(&mut d, &mut b, [0.0; DOF]).1.unwrap(); // its request goes unanswered
        for k in 1..6 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            assert_eq!(d.read_states(&mut b, 0.0), Ok(0));
            let tick = 2.0 * core::f64::consts::PI / 4095.0;
            let c = joints(&d, [k as f64 * tick; DOF]);
            let t = process_clock();
            d.write_command(&c).unwrap();
            assert!(process_clock() - t < 0.002, "write_command waited");
            assert_eq!(sim.word(0, reg::GOAL_POSITION), 2000 + k as u16); // sent at once
        }
        assert_eq!(sim.chain().collisions, 0);
    }

    #[test]
    fn replies_waiting_in_pieces_are_taken_whole_after_the_timeout() {
        let (mut d, sim) = connected();
        let mut b = vec![0.0; d.manifest().state_len()];
        read(&mut d); // the sample requested by connect
        go(&mut d, [0.0; DOF]).unwrap();
        // The next read comes after the reply timeout; the replies are queued in 50-byte pieces.
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert_eq!(d.read_states(&mut b, 0.0), Ok(1));
        assert_eq!(CoreState::read_from(&b).unwrap().fault_code, 0.0);
        assert!(sim.chain().replies.is_empty());
    }

    #[test]
    fn the_receive_time_is_when_the_read_completed_the_sample() {
        let (mut d, _sim) = connected();
        let mut b = vec![0.0; d.manifest().state_len()];
        read(&mut d);
        go(&mut d, [0.0; DOF]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20)); // the replies wait in the buffer
        let before = process_clock();
        assert_eq!(d.read_states(&mut b, 0.0), Ok(1));
        let s = CoreState::read_from(&b).unwrap();
        assert!(s.receive_time >= before && s.receive_time <= process_clock());
    }

    #[test]
    fn idle_stops_a_move_in_progress_where_it_is() {
        let (mut d, sim) = connected();
        let step = 5f64.to_radians();
        go(&mut d, [step, step, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2057); // the joints' goals are 2057 2057 2000…
        {
            // Joint 0 is on its way (21 of 57 ticks, moving); joint 1 is at rest 2 ticks short of its
            // goal, and joints 2-4 up to 40 ticks off theirs (static errors).
            let mut c = sim.chain();
            put(&mut c.regs[0], reg::PRESENT_POSITION, 2021);
            put(&mut c.regs[0], 58, 600);
            put(&mut c.regs[1], reg::PRESENT_POSITION, 2055);
        }
        read(&mut d); // the sample connect asked for
        read(&mut d); // a new one, with the move under way
        let idle = command(&d, |_| {});
        send(&mut d, &idle).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2021); // held where it is measured
        assert_eq!(sim.word(1, reg::GOAL_POSITION), 2057); // at rest: keeps its goal, no drop
        assert_eq!(sim.word(4, reg::GOAL_POSITION), 2000);
        // Later Idle commands keep that hold, wherever the arm is measured (no creep under gravity).
        put(&mut sim.chain().regs[0], reg::PRESENT_POSITION, 2015);
        read(&mut d);
        send(&mut d, &idle).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2021);
        // A new move starts from the hold.
        let held = 21.0 * 2.0 * core::f64::consts::PI / 4095.0;
        go(&mut d, [held + 0.01, step, 0.0, 0.0, 0.0]).unwrap();
        assert!(go(&mut d, [step + 0.2, step, 0.0, 0.0, 0.0]).is_err());
        // A sample too old to show where the arm is now sets no hold: the goals stay.
        let goal = sim.word(0, reg::GOAL_POSITION);
        std::thread::sleep(std::time::Duration::from_secs_f64(HOLD_AGE + 0.01));
        send(&mut d, &idle).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), goal);
        read(&mut d); // a new one sets it
        send(&mut d, &idle).unwrap();
        assert_eq!(sim.word(0, reg::GOAL_POSITION), 2015);
    }

    #[test]
    fn connect_refuses_jaw_endpoints_it_cannot_use() {
        for (open, closed) in [(2500, 2500), (3300, 900), (3100, 700)] {
            let sim = Sim::new();
            let mut d = driver();
            d.options.gripper_open_counts = Some(open);
            d.options.gripper_closed_counts = Some(closed);
            assert!(
                d.connect_port(Box::new(sim.clone())).is_err(),
                "{open} {closed}"
            );
            assert!(
                sim.chain().regs.iter().all(|r| r[40] == 0),
                "{open} {closed}"
            );
        }
        let (sim, mut d) = (Sim::new(), driver());
        d.options.gripper_open_counts = Some(3200); // the ends of the travel are fine
        d.options.gripper_closed_counts = Some(800);
        d.connect_port(Box::new(sim)).unwrap();
    }

    #[test]
    fn disconnect_holds_unless_told_to_release() {
        let (mut d, sim) = connected();
        d.disconnect().unwrap();
        assert!(sim.chain().regs.iter().all(|r| r[40] == 1));
        let c = joints(&d, [0.0; DOF]);
        assert!(d.write_command(&c).is_err());
        assert!(read(&mut d).0.q[0].is_nan());

        d.options.release_on_disconnect = true;
        d.connect_port(Box::new(sim.clone())).unwrap();
        d.disconnect().unwrap();
        assert!(sim.chain().regs.iter().all(|r| r[40] == 0));
    }

    #[test]
    fn connecting_needs_a_port_and_a_calibration() {
        let mut d = So101Driver::new().unwrap();
        assert!(matches!(d.connect(), Err(ArmError::Fault(_))));
        assert!(d.connect_port(Box::new(Sim::new())).is_err());
    }
}
