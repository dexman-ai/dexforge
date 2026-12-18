//! Mock arm driver (vendor `"mock"`) for integration tests of dexhal clients.
//!
//! `connect` and `disconnect` are no-ops. `write_command` pushes the command
//! into a fixed-depth queue whose depth is the manifest's round-trip latency.
//! Each `write_command` is one hardware cycle: it produces one state sample,
//! computed from the oldest queued command, so a command becomes visible after
//! `command_dispatch_cycles + state_staleness_cycles` further writes. One
//! sample is pending at creation. `read_states` drains the pending samples
//! oldest first; at most [`MAX_PENDING`] are kept, and older ones are dropped
//! and counted ([`MockDriver::dropped_samples`]), like an overflowing receive
//! buffer. With nothing pending a blocking read sleeps until its deadline and
//! returns [`ArmError::Timeout`] (immediately without a clock).
//!
//! In a motion [`ActiveMode`] the state echoes the commanded values: joint
//! position, velocity and torque, TCP twist and wrench. [`ActiveMode::Idle`]
//! holds the last position with zero velocity and leaves the rest unset.
//! Digital and analog outputs (looped back to the inputs) and the gripper
//! width are echoed in every mode. Fields the command leaves unset read as
//! NaN.
//!
//! With a [`HostClock`] ([`MockDriver::with_clock`], always set by the
//! plugin), `receive_time` is the clock's value at `read_states`. The state
//! echoes the `cmd_timestamp` of the command it reflects, which `write_command`
//! stamps from the clock when the caller left it `NAN`. There is no hardware
//! clock: `hw_timestamp` stays `NAN`.
//!
//! The vendor command `"echo"` copies its payload into the response.
//!
//! A learned torque observer (FACTR 2) can be installed with
//! [`MockDriver::with_torque_observer`], or through the plugin's `config` as
//! `observer=<path to .dexnext>`.
//!
//! The crate also builds as a `cdylib` exporting [`MockArm`]'s driver as a
//! `dexhal-plugin` (see [`dexhal_plugin_entry`]).

#![deny(unsafe_code)]

use std::collections::VecDeque;

use dexhal::math::{
    pose_to_xyz_quat, ActiveMode, Arm, ArmDriver, ArmError, ArmManifest, ArmMath, ArmModel,
    CoreCommand, CoreState, HostClock, ManifestError, MAX_DOF,
};

mod model;
mod plugin;

pub use plugin::dexhal_plugin_entry;

pub use model::MockArm;

/// Samples [`MockDriver`] keeps pending before dropping the oldest.
pub const MAX_PENDING: usize = 64;

/// Manifest of [`MockArm`], for clients that load it directly.
pub const MANIFEST: &str = include_str!("../manifest.yaml");

pub struct MockDriver<A, const DOF: usize, const MAX: usize> {
    manifest: ArmManifest,
    arm: Arm<A, DOF, MAX>,
    queue: VecDeque<CoreCommand>,
    held_q: [f64; MAX_DOF],
    clock: Option<HostClock>,
    pending: VecDeque<CoreState>,
    dropped: u64,
}

impl MockDriver<MockArm, 6, 1> {
    /// The driver for [`MockArm`] with the crate's [`MANIFEST`].
    pub fn default_arm() -> Result<Self, ManifestError> {
        Self::new(MANIFEST)
    }
}

impl<A: ArmModel<DOF, MAX>, const DOF: usize, const MAX: usize> MockDriver<A, DOF, MAX> {
    /// Build the driver from manifest text whose `driver:` field equals `A::NAME`.
    pub fn new(manifest_text: &'static str) -> Result<Self, ManifestError> {
        let manifest = ArmManifest::from_text::<A, DOF, MAX>(manifest_text)?;
        let depth = manifest.command_dispatch_cycles as usize
            + manifest.state_staleness_cycles as usize
            + 1;
        let queue = (0..depth).map(|_| CoreCommand::IDLE).collect();
        let mut driver = Self {
            manifest,
            arm: Arm::new(),
            queue,
            held_q: [0.0; MAX_DOF],
            clock: None,
            pending: VecDeque::with_capacity(MAX_PENDING),
            dropped: 0,
        };
        driver.sample();
        Ok(driver)
    }

    /// Samples lost to an overflowing pending queue.
    pub fn dropped_samples(&self) -> u64 {
        self.dropped
    }

    /// Samples waiting for `read_states`.
    pub fn pending_samples(&self) -> usize {
        self.pending.len()
    }

    /// One hardware cycle: sample the state the oldest queued command produces.
    fn sample(&mut self) {
        let cmd = self.queue.front().copied().unwrap_or(CoreCommand::IDLE);
        let moving = cmd.active_mode() != Some(ActiveMode::Idle);

        if moving {
            for i in 0..DOF {
                if cmd.target_q[i].is_finite() {
                    self.held_q[i] = cmd.target_q[i];
                }
            }
        }

        let mut q = [0.0; DOF];
        q.copy_from_slice(&self.held_q[..DOF]);

        let mut state = CoreState::UNKNOWN;
        state.q = self.held_q;
        let or_zero = |v: f64| if moving && v.is_finite() { v } else { 0.0 };
        for i in 0..DOF {
            state.qd[i] = or_zero(cmd.target_qd[i]);
            state.torques[i] = or_zero(cmd.target_torques[i]);
        }
        state.tcp_pose = pose_to_xyz_quat(&self.arm.fk(&q));
        if moving {
            state.tcp_twist = cmd.target_twist;
            state.wrench = cmd.target_wrench;
        }
        state.io_digital_in = cmd.io_digital_out_state;
        state.io_analog_in = cmd.io_analog_out;
        state.gripper_width = cmd.gripper_target_width;
        state.cmd_timestamp_echo = cmd.cmd_timestamp;

        if self.pending.len() == MAX_PENDING {
            self.pending.pop_front();
            self.dropped += 1;
        }
        self.pending.push_back(state);
    }

    /// Stamp `receive_time` (and unset `cmd_timestamp`) with `clock`.
    pub fn with_clock(mut self, clock: HostClock) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Install a learned torque observer (`.dexnext` bytes; see
    /// [`Arm::set_torque_observer`]) and advertise it in the manifest.
    pub fn with_torque_observer(mut self, bytes: &'static [u8]) -> Result<Self, ArmError> {
        self.arm.set_torque_observer(bytes)?;
        self.manifest.has_torque_observer = true;
        Ok(self)
    }
}

impl<A: ArmModel<DOF, MAX>, const DOF: usize, const MAX: usize> ArmDriver
    for MockDriver<A, DOF, MAX>
{
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        Ok(())
    }

    fn disconnect(&mut self) -> Result<(), ArmError> {
        Ok(())
    }

    fn read_states(&mut self, buffer: &mut [f64], deadline: f64) -> Result<usize, ArmError> {
        let len = self.manifest.state_len();
        let capacity = buffer.len() / len;
        if capacity == 0 {
            return Err(ArmError::BufferTooSmall);
        }
        if self.pending.is_empty() {
            let now = self.clock.map(|clock| clock());
            if deadline <= 0.0 || now.is_some_and(|now| deadline <= now) {
                return Ok(0);
            }
            // Single-threaded: nothing can arrive before the deadline.
            if let Some(now) = now {
                std::thread::sleep(std::time::Duration::from_secs_f64(deadline - now));
            }
            return Err(ArmError::Timeout);
        }
        let receive_time = self.clock.map_or(f64::NAN, |clock| clock());
        let n = capacity.min(self.pending.len());
        for (record, mut state) in buffer.chunks_exact_mut(len).zip(self.pending.drain(..n)) {
            state.receive_time = receive_time;
            state.write_to(record)?;
            record[CoreState::LEN..].fill(f64::NAN);
        }
        Ok(n)
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        let mut cmd = CoreCommand::read_from(cmd_buffer)?;
        if cmd.cmd_timestamp.is_nan() {
            cmd.cmd_timestamp = self.clock.map_or(f64::NAN, |clock| clock());
        }
        let mode = cmd
            .active_mode()
            .ok_or(ArmError::Fault("unknown control_mode"))?;
        if !self.manifest.supports_mode(mode) {
            return Err(ArmError::NotSupported);
        }
        self.queue.pop_front();
        self.queue.push_back(cmd);
        self.sample();
        Ok(())
    }

    fn handle_vendor_command(
        &mut self,
        cmd_name: &str,
        payload: &[u8],
        response: &mut [u8],
    ) -> Result<usize, ArmError> {
        if cmd_name != "echo" {
            return Err(ArmError::NotSupported);
        }
        let out = response
            .get_mut(..payload.len())
            .ok_or(ArmError::BufferTooSmall)?;
        out.copy_from_slice(payload);
        Ok(payload.len())
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }
}
