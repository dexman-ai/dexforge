//! The [`UrDriver`]: one `ArmDriver` implementation for every UR model and
//! variant of this crate (spec.md part A, WI-22 … WI-33).
//!
//! A variant ([`UrVariant`]) only names the kinematic model and the manifest
//! text; the register contract, script, RTDE and Dashboard handling are
//! shared.

use core::marker::PhantomData;
use std::string::{String, ToString};
use std::time::{Duration, Instant};
use std::vec::Vec;

use dexhal::math::{
    ActiveMode, Arm, ArmDriver, ArmError, ArmManifest, ArmMath, CoreCommand, CoreState, HostClock,
    ModelError, Payload,
};

use super::convert::{self, GripperCounts, GripperScale, GRIPPER_HOLD};
use super::dashboard::{safety_mode, Dashboard};
use super::registers::{
    self as reg, block, cmd_type, config_result, flags, input_double, input_int, output_double,
    output_int,
};
use super::rtde::{Rtde, RtdeError};
use super::script::{self, ScriptParams};
use super::vendor::{GripperModel, UrConfig};

pub use super::{InitError, UrVariant, DOF};

/// Connection options (the plugin's config blob, see [`UrOptions::parse`]).
#[derive(Clone, Debug, PartialEq)]
pub struct UrOptions {
    /// Controller address.
    pub host: String,
    /// Enable config block 5 (wrench injection) regardless of the manifest.
    /// Simulation only.
    pub test_injection: bool,
    /// Power on and release the brakes in `connect` when the arm is not
    /// running (needs remote control on e-Series).
    pub power_on: bool,
    /// Timeout of each blocking step (socket I/O, acks, handshakes).
    pub timeout: Duration,
    /// Kernel rate override (Hz) for this deployment. Below the controller
    /// rate (`ur.controller_freq_hz`) it selects waypoint mode: position
    /// references are interpolated in the script (D1). `None` keeps the
    /// manifest's `control_freq_hz`.
    pub control_freq_hz: Option<u32>,
}

impl Default for UrOptions {
    fn default() -> Self {
        UrOptions {
            host: "127.0.0.1".to_string(),
            test_injection: false,
            power_on: true,
            timeout: Duration::from_secs(2),
            control_freq_hz: None,
        }
    }
}

impl UrOptions {
    /// Options for `host`.
    pub fn new(host: &str) -> UrOptions {
        UrOptions {
            host: host.to_string(),
            ..UrOptions::default()
        }
    }

    /// Parse `key=value` pairs separated by newlines, `;` or `,`: `host`,
    /// `test_injection` (`true`/`false`), `power_on`, `timeout_ms`,
    /// `control_freq_hz`. An empty blob is the default (localhost).
    pub fn parse(config: &[u8]) -> Result<UrOptions, ArmError> {
        let text =
            core::str::from_utf8(config).map_err(|_| ArmError::Fault("UR config is not UTF-8"))?;
        let mut o = UrOptions::default();
        let bad = ArmError::Fault(
            "UR config: expected host=…, test_injection=…, power_on=…, timeout_ms=…, control_freq_hz=…",
        );
        for item in text
            .split(['\n', ';', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (k, v) = item.split_once('=').ok_or(bad)?;
            let (k, v) = (k.trim(), v.trim());
            let flag = |v: &str| match v {
                "true" | "1" => Ok(true),
                "false" | "0" => Ok(false),
                _ => Err(bad),
            };
            match k {
                "host" if !v.is_empty() => o.host = v.to_string(),
                "test_injection" => o.test_injection = flag(v)?,
                "power_on" => o.power_on = flag(v)?,
                "timeout_ms" => {
                    o.timeout = Duration::from_millis(v.parse().map_err(|_| bad)?);
                }
                "control_freq_hz" => o.control_freq_hz = Some(v.parse().map_err(|_| bad)?),
                _ => return Err(bad),
            }
        }
        Ok(o)
    }
}

/// `fault_code` values (C7).
pub mod fault {
    pub const OK: f64 = 0.0;
    /// Controller fault or safety violation.
    pub const CONTROLLER: f64 = 1.0;
    /// Protective or safeguard stop.
    pub const PROTECTIVE_STOP: f64 = 2.0;
    /// Emergency stop.
    pub const EMERGENCY_STOP: f64 = 3.0;
    /// Not powered / brakes engaged (robot mode not RUNNING).
    pub const NOT_RUNNING: f64 = 4.0;
    /// Register contract: version mismatch or a refused config block.
    pub const CONTRACT: f64 = 5.0;
    /// Link: control script not running, or the RTDE stream is stale.
    pub const LINK: f64 = 6.0;
}

/// RTDE output recipe (fixed part; the registers are appended).
const OUTPUTS: &[&str] = &[
    "timestamp",
    "actual_q",
    "actual_qd",
    "actual_current",
    "actual_TCP_pose",
    "actual_TCP_speed",
    "actual_TCP_force",
    "joint_temperatures",
    "robot_mode",
    "safety_mode",
    "runtime_state",
    "speed_scaling",
    "actual_digital_input_bits",
    "standard_analog_input0",
    "standard_analog_input1",
    "payload",
    "payload_cog",
    "tcp_offset",
];

/// Offsets in the flat output sample.
#[derive(Clone, Copy, Debug, Default)]
struct OutIdx {
    timestamp: usize,
    q: usize,
    qd: usize,
    current: usize,
    tcp_pose: usize,
    tcp_speed: usize,
    tcp_force: usize,
    temperature: usize,
    robot_mode: usize,
    safety_mode: usize,
    runtime_state: usize,
    speed_scaling: usize,
    digital_in: usize,
    analog_in0: usize,
    analog_in1: usize,
    payload: usize,
    payload_cog: usize,
    tcp_offset: usize,
    /// Output int register 24.
    int0: usize,
    /// Output double register 24.
    double0: usize,
}

const N_IN_INT: usize = input_int::HW_TIMESTAMP - reg::FIRST + 1;
const N_IN_DOUBLE: usize = input_double::COUNT;
/// Flat input layout: ints 24–34, doubles 24–47, then the I/O fields.
const IN_STD_MASK: usize = N_IN_INT + N_IN_DOUBLE;
const IN_STD_VALUE: usize = IN_STD_MASK + 1;
const IN_CONF_MASK: usize = IN_STD_MASK + 2;
const IN_CONF_VALUE: usize = IN_STD_MASK + 3;
const IN_ANALOG_MASK: usize = IN_STD_MASK + 4;
const IN_ANALOG_TYPE: usize = IN_STD_MASK + 5;
const IN_ANALOG0: usize = IN_STD_MASK + 6;
const IN_SLOTS: usize = IN_STD_MASK + 8;

const fn ii(register: usize) -> usize {
    register - reg::FIRST
}

const fn id(register: usize) -> usize {
    N_IN_INT + register - reg::FIRST
}

fn input_names() -> Vec<String> {
    let mut v = Vec::with_capacity(IN_SLOTS);
    for r in input_int::SENT {
        v.push(std::format!("input_int_register_{r}"));
    }
    for r in reg::FIRST..reg::END {
        v.push(std::format!("input_double_register_{r}"));
    }
    for n in [
        "standard_digital_output_mask",
        "standard_digital_output",
        "configurable_digital_output_mask",
        "configurable_digital_output",
        "standard_analog_output_mask",
        "standard_analog_output_type",
        "standard_analog_output_0",
        "standard_analog_output_1",
    ] {
        v.push(n.to_string());
    }
    v
}

fn output_names() -> Vec<String> {
    let mut v: Vec<String> = OUTPUTS.iter().map(|s| s.to_string()).collect();
    for r in output_int::READ {
        v.push(std::format!("output_int_register_{r}"));
    }
    for r in output_double::READ {
        v.push(std::format!("output_double_register_{r}"));
    }
    v
}

/// Host-side copies of the slow configuration (D8).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shadow {
    /// Block 1: mass, CoG, inertia (UR order), TCP (rotation vector), gravity
    /// (UR direction).
    payload_tcp_gravity: [f64; 19],
    /// Block 3, as last acknowledged or queued.
    admittance: Option<[f64; 24]>,
}

impl Shadow {
    const DEFAULT: Shadow = Shadow {
        payload_tcp_gravity: {
            let mut b = [0.0; 19];
            b[18] = dexhal::math::STANDARD_GRAVITY;
            b
        },
        admittance: None,
    };
}

/// A config block waiting for its acknowledgement.
#[derive(Clone, Copy, Debug)]
struct PendingConfig {
    block: i32,
    payload: [f64; 24],
    seq: i32,
    since: Instant,
}

/// Live session state.
struct Link {
    rtde: Rtde,
    out: OutIdx,
    /// Input recipe values of the last packet.
    values: [f64; IN_SLOTS],
    /// Last decoded output sample (recipe order).
    sample: Vec<f64>,
    /// Receive time of `sample` (`NAN` before the first).
    sample_at: f64,
    /// RTDE output period (s), for gap counting.
    period: f64,
    /// Controller timestamp of the previous sample.
    last_hw: f64,
    /// Output samples the controller sent that never arrived (timestamp gaps).
    dropped: u64,
    clock: HostClock,
    last_us: i64,
    /// `CoreCommand::cmd_timestamp` for the next send; `NAN` stamps the clock.
    next_cmd_time: f64,
    /// `CoreCommand::hw_timestamp` for the next send; `NAN` = the newest
    /// sample's.
    next_hw_timestamp: f64,
    /// Wire stamp → `cmd_timestamp` (s), for the echo.
    ring: [(i32, f64); 512],
    ring_pos: usize,
    config_seq: i32,
    pending: Option<PendingConfig>,
    /// Last config result was a refusal (`fault_code` 5 until the next ack).
    config_nack: bool,
    flags: i32,
    gripper: GripperCounts,
    scale: Option<GripperScale>,
}

impl Link {
    fn i(&self, register: usize) -> i32 {
        self.sample[self.out.int0 + register - reg::FIRST] as i32
    }

    fn d(&self, register: usize) -> f64 {
        self.sample[self.out.double0 + register - reg::FIRST]
    }

    fn v(&self, offset: usize, k: usize) -> f64 {
        self.sample[offset + k]
    }

    fn arr6(&self, offset: usize) -> [f64; 6] {
        core::array::from_fn(|k| self.sample[offset + k])
    }

    /// Stamp the input values with the command's `cmd_timestamp`, or the
    /// host-clock send time when it has none, in µs on the wire (modulo 2³¹;
    /// strictly increasing within a session), and its `hw_timestamp` (or
    /// the newest sample's) in ms. The echo returns the
    /// unrounded stamp.
    fn stamp(&mut self) {
        let mut t = core::mem::replace(&mut self.next_cmd_time, f64::NAN);
        if !t.is_finite() {
            t = (self.clock)();
        }
        let mut us = libm::floor(t * 1e6) as i64;
        if us <= self.last_us {
            us = self.last_us + 1;
        }
        self.last_us = us;
        let wire = convert::timestamp_to_wire(us as f64 * 1e-6);
        self.values[ii(input_int::CMD_TIMESTAMP)] = wire as f64;
        self.ring[self.ring_pos] = (wire, t);
        self.ring_pos = (self.ring_pos + 1) % self.ring.len();
        let mut hw = core::mem::replace(&mut self.next_hw_timestamp, f64::NAN);
        if !hw.is_finite() {
            hw = self.last_hw;
        }
        self.values[ii(input_int::HW_TIMESTAMP)] = convert::hw_timestamp_to_wire(hw) as f64;
    }

    /// `cmd_timestamp` (s) of the command whose stamp is `wire`.
    fn echo_time(&self, wire: i32) -> f64 {
        self.ring
            .iter()
            .find(|(w, t)| *w == wire && t.is_finite())
            .map_or(f64::NAN, |(_, t)| *t)
    }

    fn send(&mut self) -> Result<(), ArmError> {
        self.stamp();
        self.rtde.send(&self.values).map_err(rtde_fault)
    }

    /// Decode the oldest unread sample into `sample`: without waiting
    /// (`deadline` `None`) or blocking until `deadline`. `false`: none.
    fn poll(&mut self, deadline: Option<Instant>) -> Result<bool, ArmError> {
        let Some(at) = self
            .rtde
            .recv(&mut self.sample, deadline)
            .map_err(rtde_fault)?
        else {
            return Ok(false);
        };
        self.sample_at = at;
        let hw = self.v(self.out.timestamp, 0);
        let gap = hw - self.last_hw;
        if gap > 1.5 * self.period {
            self.dropped += (gap / self.period).round() as u64 - 1;
        }
        self.last_hw = hw;
        Ok(true)
    }

    /// Drain every unread sample, keeping the newest.
    fn refresh(&mut self) -> Result<(), ArmError> {
        while self.poll(None)? {}
        Ok(())
    }

    /// Wait for at least one new sample, then drain to the newest.
    fn next_sample(&mut self, timeout: Duration) -> Result<(), ArmError> {
        if !self.poll(Some(Instant::now() + timeout))? {
            return Err(ArmError::Fault("no RTDE sample within the timeout"));
        }
        self.refresh()
    }

    fn config_values(&mut self, block_id: i32, payload: &[f64; 24], seq: i32) {
        self.values[ii(input_int::CMD_TYPE)] = cmd_type::CONFIG as f64;
        self.values[ii(input_int::CONFIG_BLOCK)] = block_id as f64;
        self.values[ii(input_int::CONFIG_SEQ)] = seq as f64;
        for (k, v) in payload.iter().enumerate() {
            self.values[id(input_double::CONFIG_PAYLOAD) + k] = *v;
        }
    }

    /// Acknowledgement of `seq`, if the latest sample carries it.
    fn ack(&self, seq: i32) -> Option<i32> {
        (self.i(output_int::CONFIG_ACK_SEQ) == seq).then(|| self.i(output_int::CONFIG_RESULT))
    }

    fn standstill(&self, eps: f64) -> bool {
        (0..DOF).all(|k| self.v(self.out.qd, k).abs() < eps)
    }
}

fn rtde_fault(e: RtdeError) -> ArmError {
    ArmError::Fault(match e {
        RtdeError::Io(_) => "RTDE connection failed",
        RtdeError::Protocol(p) => p,
        RtdeError::NotFound(_) => "RTDE field not supported by this controller",
        RtdeError::InUse(_) => {
            "RTDE input register in use by another client (disable other RTDE/URCap clients)"
        }
    })
}

fn result_error(result: i32) -> ArmError {
    match result {
        config_result::NOT_ALLOWED => {
            ArmError::Fault("UR refused the config block: arm not at standstill")
        }
        config_result::INVALID => ArmError::Fault("UR refused the config block: invalid values"),
        config_result::UNKNOWN => ArmError::NotSupported,
        _ => ArmError::Fault("UR config block failed"),
    }
}

fn finite6(v: &[f64]) -> Option<[f64; 6]> {
    let a: [f64; 6] = core::array::from_fn(|k| v[k]);
    a.iter().all(|x| x.is_finite()).then_some(a)
}

fn or_zero6(v: &[f64]) -> [f64; 6] {
    finite6(v).unwrap_or([0.0; 6])
}

fn le_f64s<const N: usize>(payload: &[u8]) -> Result<[f64; N], ArmError> {
    if payload.len() != 8 * N {
        return Err(ArmError::Fault(
            "vendor command payload has the wrong length",
        ));
    }
    let v: [f64; N] = core::array::from_fn(|k| {
        f64::from_le_bytes(payload[8 * k..8 * k + 8].try_into().unwrap_or([0; 8]))
    });
    if v.iter().all(|x| x.is_finite()) {
        Ok(v)
    } else {
        Err(ModelError::NonFinite.into())
    }
}

fn pad24(v: &[f64]) -> [f64; 24] {
    let mut out = [0.0; 24];
    out[..v.len()].copy_from_slice(v);
    out
}

/// The UR driver, generic over the variant.
pub struct UrDriver<V: UrVariant<MAX>, const MAX: usize> {
    manifest: ArmManifest,
    vendor: UrConfig,
    arm: Arm<V::Arm, DOF, MAX>,
    options: UrOptions,
    shadow: Shadow,
    /// Send block 1 at connect (a setter ran while disconnected); otherwise
    /// the controller's payload and TCP are adopted.
    startup_block1: bool,
    link: Option<Link>,
    clock: HostClock,
    _variant: PhantomData<fn() -> V>,
}

impl<V: UrVariant<MAX>, const MAX: usize> UrDriver<V, MAX> {
    /// Parse the variant's manifest (dexhal part and `ur:` section).
    pub fn parse_manifest() -> Result<(ArmManifest, UrConfig), InitError> {
        super::parse_variant_manifest::<V, MAX>()
    }

    /// Build the driver; nothing is connected until [`ArmDriver::connect`].
    /// `clock` is the host's [`HostClock`] (`dexhal_plugin::perf_counter`
    /// unless the host supplies another): every host-side time —
    /// `receive_time` and the command stamps the driver makes itself when a
    /// command has no `cmd_timestamp` — is on it.
    pub fn new(options: UrOptions, clock: HostClock) -> Result<Self, InitError> {
        let (mut manifest, mut vendor) = Self::parse_manifest()?;
        vendor.test_injection |= options.test_injection;
        if let Some(hz) = options.control_freq_hz {
            super::check_kernel_rate(hz, vendor.controller_freq_hz)?;
            manifest.control_freq_hz = hz;
        }
        Ok(UrDriver {
            manifest,
            vendor,
            arm: Arm::new(),
            options,
            shadow: Shadow::DEFAULT,
            startup_block1: false,
            link: None,
            clock,
            _variant: PhantomData,
        })
    }

    /// The parsed `ur:` section (with option overrides applied).
    pub fn vendor_config(&self) -> &UrConfig {
        &self.vendor
    }

    pub fn is_connected(&self) -> bool {
        self.link.is_some()
    }

    fn has_gripper(&self) -> bool {
        self.vendor.gripper != GripperModel::None
    }

    /// Controller period (s): the script cycle.
    fn time_slice(&self) -> f64 {
        1.0 / f64::from(self.vendor.controller_freq_hz.max(1))
    }

    /// Whether the kernel streams sparse waypoints (D1).
    pub fn waypoint_mode(&self) -> bool {
        self.manifest.control_freq_hz < self.vendor.controller_freq_hz
    }

    fn waypoint_period(&self) -> f64 {
        if self.waypoint_mode() {
            1.0 / f64::from(self.manifest.control_freq_hz.max(1))
        } else {
            0.0
        }
    }

    fn watchdog_cycles(&self) -> i32 {
        let ms = self.manifest.hardware_watchdog_ms;
        if ms.is_finite() && ms > 0.0 {
            libm::ceil(ms * 1e-3 / self.time_slice()) as i32
        } else {
            250
        }
    }

    fn script_params(&self) -> ScriptParams {
        let m = &self.manifest;
        let pick = |v: f64, fallback: f64| {
            if v.is_finite() && v > 0.0 {
                v
            } else {
                fallback
            }
        };
        ScriptParams {
            time_slice: self.time_slice(),
            waypoint_period: self.waypoint_period(),
            watchdog_cycles: self.watchdog_cycles(),
            has_gripper: self.has_gripper(),
            vendor: self.vendor,
            joint_speed: core::array::from_fn(|k| pick(m.velocity_limits[k], 1.0)),
            joint_accel: core::array::from_fn(|k| pick(m.acceleration_limits[k], 5.0)),
            cartesian: [
                pick(m.cartesian_velocity_limits[0], 1.0),
                pick(m.cartesian_acceleration_limits[0], 5.0),
                pick(m.cartesian_velocity_limits[1], 3.0),
                pick(m.cartesian_acceleration_limits[1], 15.0),
            ],
        }
    }

    fn gripper_scale(&self, open: i32, closed: i32) -> Option<GripperScale> {
        let scale = GripperScale {
            open,
            closed,
            max_width: if self.manifest.gripper_max_width > 0.0 {
                self.manifest.gripper_max_width
            } else {
                0.085
            },
            speed_range: self.vendor.gripper_speed_range,
            force_range: self.vendor.gripper_force_range,
        };
        (self.has_gripper() && scale.calibrated()).then_some(scale)
    }

    fn link(&mut self) -> Result<&mut Link, ArmError> {
        self.link
            .as_mut()
            .ok_or(ArmError::Fault("UR driver is not connected"))
    }

    fn dashboard(&self) -> Result<Dashboard, ArmError> {
        Dashboard::connect(&self.options.host, self.options.timeout)
            .map_err(|_| ArmError::Fault("cannot reach the UR Dashboard server (port 29999)"))
    }

    fn upload(&self, module: &str) -> Result<(), ArmError> {
        let program = script::assemble(module, &self.script_params())
            .map_err(|_| ArmError::Fault("UR script assembly failed"))?;
        script::upload(&self.options.host, 30003, &program, self.options.timeout)
            .map_err(|_| ArmError::Fault("cannot upload the UR script (port 30003)"))
    }

    /// Load the control script and wait for its echo and contract version.
    fn start_script(&mut self) -> Result<(), ArmError> {
        let main = if self.has_gripper() {
            "main_gripper"
        } else {
            "main"
        };
        self.upload("no_op")?;
        std::thread::sleep(Duration::from_millis(300));
        self.upload(main)?;
        let timeout = self.options.timeout.max(Duration::from_secs(5));
        let slice = Duration::from_secs_f64(self.time_slice());
        let link = self.link()?;
        link.config_seq = 0;
        link.pending = None;
        link.config_nack = false;
        link.flags = 0;
        link.values[ii(input_int::CMD_FLAGS)] = 0.0;
        link.values[ii(input_int::CMD_TYPE)] = cmd_type::STOP as f64;
        let start = Instant::now();
        let mut resent = false;
        loop {
            let link = self.link()?;
            link.send()?;
            link.next_sample(Duration::from_millis(100))?;
            let echo = link.i(output_int::CMD_TIMESTAMP_ECHO);
            let version = link.i(output_int::CONTRACT_VERSION);
            if version == reg::CONTRACT_VERSION && link.echo_time(echo).is_finite() {
                return Ok(());
            }
            if version > 0 && version != reg::CONTRACT_VERSION {
                return Err(ArmError::Fault(
                    "UR script reports another register contract version",
                ));
            }
            let playing = link.v(link.out.runtime_state, 0) as i32 == 2;
            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return Err(ArmError::Fault(
                    "UR control script did not start (check the PolyScope log for a script error)",
                ));
            }
            // a program sent while the controller is busy (just powered up,
            // the previous program still stopping) can be dropped: resend once
            if !resent && !playing && elapsed >= timeout / 2 {
                resent = true;
                self.upload(main)?;
            }
            std::thread::sleep(slice);
        }
    }

    /// Send `block` and wait for its acknowledgement; earlier pending blocks
    /// are completed first.
    fn send_config(&mut self, block_id: i32, payload: &[f64]) -> Result<(), ArmError> {
        let len = block::len(block_id).ok_or(ArmError::NotSupported)?;
        if payload.len() != len {
            return Err(ArmError::Fault("config payload has the wrong length"));
        }
        self.flush_pending()?;
        let timeout = self.options.timeout;
        let link = self.link()?;
        link.config_seq += 1;
        let seq = link.config_seq;
        let payload = pad24(payload);
        let deadline = Instant::now() + timeout;
        loop {
            link.config_values(block_id, &payload, seq);
            link.send()?;
            link.next_sample(Duration::from_millis(50))?;
            if let Some(result) = link.ack(seq) {
                link.config_nack = result != config_result::OK;
                return if result == config_result::OK {
                    Ok(())
                } else {
                    Err(result_error(result))
                };
            }
            if Instant::now() >= deadline {
                return Err(ArmError::Fault("UR config block was not acknowledged"));
            }
        }
    }

    /// Complete a queued config block synchronously.
    fn flush_pending(&mut self) -> Result<(), ArmError> {
        let timeout = self.options.timeout;
        let link = self.link()?;
        let Some(p) = link.pending else { return Ok(()) };
        let deadline = Instant::now() + timeout;
        loop {
            link.refresh()?;
            if let Some(result) = link.ack(p.seq) {
                link.pending = None;
                link.config_nack = result != config_result::OK;
                return if result == config_result::OK {
                    Ok(())
                } else {
                    Err(result_error(result))
                };
            }
            if Instant::now() >= deadline {
                link.pending = None;
                return Err(ArmError::Fault("UR config block was not acknowledged"));
            }
            link.config_values(p.block, &p.payload, p.seq);
            link.send()?;
            link.next_sample(Duration::from_millis(50))?;
        }
    }

    /// Set or clear a command flag bit and wait for the script's echo.
    fn flag_handshake(
        &mut self,
        bit: i32,
        done: impl Fn(&Link) -> Option<Result<(), ArmError>>,
        timeout: Duration,
    ) -> Result<(), ArmError> {
        self.flush_pending()?;
        let link = self.link()?;
        link.flags |= bit;
        link.values[ii(input_int::CMD_FLAGS)] = link.flags as f64;
        let deadline = Instant::now() + timeout;
        let result = loop {
            link.send()?;
            link.next_sample(Duration::from_millis(100))?;
            if let Some(r) = done(link) {
                break r;
            }
            if Instant::now() >= deadline {
                break Err(ArmError::Fault("UR did not acknowledge the command flag"));
            }
        };
        link.flags &= !bit;
        link.values[ii(input_int::CMD_FLAGS)] = link.flags as f64;
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            link.send()?;
            link.next_sample(Duration::from_millis(100))?;
            if link.i(output_int::CMD_FLAGS_ECHO) & (bit | (bit << 8)) == 0
                || Instant::now() >= deadline
            {
                break;
            }
        }
        result
    }

    /// Wait for standstill with Idle commands (bounded).
    fn idle_until_still(&mut self, timeout: Duration) -> Result<(), ArmError> {
        let eps = self.vendor.standstill_eps;
        let link = self.link()?;
        link.values[ii(input_int::CMD_TYPE)] = cmd_type::STOP as f64;
        let deadline = Instant::now() + timeout;
        loop {
            link.send()?;
            link.next_sample(Duration::from_millis(100))?;
            if link.standstill(eps) || Instant::now() >= deadline {
                return Ok(());
            }
        }
    }

    fn adopt_controller_config(&mut self) -> Result<(), ArmError> {
        let link = self
            .link
            .as_ref()
            .ok_or(ArmError::Fault("UR driver is not connected"))?;
        let mass = link.v(link.out.payload, 0);
        let cog = [
            link.v(link.out.payload_cog, 0),
            link.v(link.out.payload_cog, 1),
            link.v(link.out.payload_cog, 2),
        ];
        let tcp = link.arr6(link.out.tcp_offset);
        let b = &mut self.shadow.payload_tcp_gravity;
        b[0] = mass;
        b[1..4].copy_from_slice(&cog);
        b[4..10].fill(0.0);
        b[10..16].copy_from_slice(&tcp);
        let gravity = *self.arm.gravity();
        b[16..19].copy_from_slice(&convert::gravity_to_ur(&gravity));
        if mass.is_finite() && cog.iter().all(|v| v.is_finite()) {
            self.arm.apply_payload(mass.max(0.0), cog, [0.0; 9])?;
        }
        if tcp.iter().all(|v| v.is_finite()) {
            self.arm.apply_tcp_offset(convert::ur_to_pose7(&tcp))?;
        }
        Ok(())
    }

    fn connect_inner(&mut self) -> Result<(), ArmError> {
        let mut dash = self.dashboard()?;
        let mode = dash
            .robot_mode()
            .map_err(|_| ArmError::Fault("UR Dashboard query failed"))?;
        if mode != "RUNNING" {
            if !self.options.power_on {
                return Err(ArmError::Fault(
                    "UR arm is not powered on (robotmode != RUNNING)",
                ));
            }
            if dash.remote_control().ok().flatten() == Some(false) {
                return Err(ArmError::Fault(
                    "UR arm is off and the controller is not in remote control",
                ));
            }
            dash.power_up(Duration::from_secs(30))
                .map_err(ArmError::Fault)?;
        }

        let inputs = input_names();
        let outputs = output_names();
        let in_refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let out_refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
        // state at the controller rate in either mode: the freshest sample
        // is read each kernel tick (C5)
        let freq = f64::from(self.vendor.controller_freq_hz.clamp(1, 500));
        // The controller frees a closed client's input registers a moment
        // after the socket closes: a quick reconnect can still see them taken.
        let deadline = Instant::now() + self.options.timeout.max(Duration::from_secs(2));
        let rtde = loop {
            match Rtde::start(
                &self.options.host,
                freq,
                &out_refs,
                &in_refs,
                self.options.timeout,
                self.clock,
            ) {
                Err(RtdeError::InUse(_)) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(200));
                }
                r => break r.map_err(rtde_fault)?,
            }
        };
        let o = &rtde.output;
        let out_slots = o.slots;
        let idx = |n: &str| {
            o.offset(n)
                .ok_or(ArmError::Fault("RTDE output recipe mismatch"))
        };
        let out = OutIdx {
            timestamp: idx("timestamp")?,
            q: idx("actual_q")?,
            qd: idx("actual_qd")?,
            current: idx("actual_current")?,
            tcp_pose: idx("actual_TCP_pose")?,
            tcp_speed: idx("actual_TCP_speed")?,
            tcp_force: idx("actual_TCP_force")?,
            temperature: idx("joint_temperatures")?,
            robot_mode: idx("robot_mode")?,
            safety_mode: idx("safety_mode")?,
            runtime_state: idx("runtime_state")?,
            speed_scaling: idx("speed_scaling")?,
            digital_in: idx("actual_digital_input_bits")?,
            analog_in0: idx("standard_analog_input0")?,
            analog_in1: idx("standard_analog_input1")?,
            payload: idx("payload")?,
            payload_cog: idx("payload_cog")?,
            tcp_offset: idx("tcp_offset")?,
            int0: idx("output_int_register_24")?,
            double0: idx("output_double_register_24")?,
        };
        if rtde.input.slots != IN_SLOTS {
            return Err(ArmError::Fault("RTDE input recipe mismatch"));
        }
        let mut values = [0.0; IN_SLOTS];
        values[ii(input_int::REFLEX_ACTION)] = reg::reflex::ACTION_DISABLED as f64;
        values[ii(input_int::WATCHDOG_CYCLES)] = self.watchdog_cycles() as f64;
        values[ii(input_int::GRIPPER_POSITION)] = GRIPPER_HOLD[0] as f64;
        for k in 0..6 {
            values[id(input_double::REFLEX_THRESHOLD) + k] = -1.0;
        }
        self.link = Some(Link {
            rtde,
            out,
            values,
            sample: std::vec![f64::NAN; out_slots],
            sample_at: f64::NAN,
            period: 1.0 / freq,
            last_hw: f64::NAN,
            dropped: 0,
            clock: self.clock,
            last_us: 0,
            next_cmd_time: f64::NAN,
            next_hw_timestamp: f64::NAN,
            ring: [(i32::MIN, f64::NAN); 512],
            ring_pos: 0,
            config_seq: 0,
            pending: None,
            config_nack: false,
            flags: 0,
            gripper: GRIPPER_HOLD,
            scale: self.gripper_scale(
                self.vendor.gripper_open_counts,
                self.vendor.gripper_closed_counts,
            ),
        });
        let timeout = self.options.timeout;
        let link = self.link()?;
        link.next_sample(timeout)?;
        let safety = link.v(link.out.safety_mode, 0) as i32;
        if safety != safety_mode::NORMAL && safety != safety_mode::REDUCED {
            return Err(ArmError::Fault(
                "UR safety mode is not normal (clear the stop first)",
            ));
        }

        self.start_script()?;
        if self.has_gripper() {
            self.check_gripper()?;
        }
        if self.startup_block1 {
            let b = self.shadow.payload_tcp_gravity;
            self.send_config(block::PAYLOAD_TCP_GRAVITY, &b)?;
        } else {
            self.adopt_controller_config()?;
        }
        Ok(())
    }

    /// The gripper thread must echo the command stamp within the timeout.
    fn check_gripper(&mut self) -> Result<(), ArmError> {
        let timeout = self.options.timeout.max(Duration::from_secs(5));
        let link = self.link()?;
        let deadline = Instant::now() + timeout;
        loop {
            link.send()?;
            link.next_sample(Duration::from_millis(100))?;
            if link
                .echo_time(link.i(output_int::GRIPPER_CMD_TIMESTAMP_ECHO))
                .is_finite()
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(ArmError::Fault(
                    "Robotiq gripper does not respond (URCap installed and gripper connected?)",
                ));
            }
        }
    }

    fn close_link(&mut self) {
        if let Some(link) = self.link.take() {
            link.rtde.close();
        }
    }

    /// Queue block 3 when the admittance parameters change (D8).
    fn admittance_block(cmd: &CoreCommand, with_k: bool) -> Result<[f64; 24], ArmError> {
        let m = finite6(&cmd.task_mass_m);
        let d = finite6(&cmd.task_damping_b);
        let (Some(m), Some(d)) = (m, d) else {
            return Err(ModelError::NonFinite.into());
        };
        let k = if with_k {
            finite6(&cmd.task_stiffness_k).ok_or(ModelError::NonFinite)?
        } else {
            [0.0; 6]
        };
        let frame = if cmd.task_frame.iter().all(|v| v.is_finite()) {
            convert::pose7_to_ur(&cmd.task_frame)
        } else {
            [0.0; 6]
        };
        let mut b = [0.0; 24];
        b[0..6].copy_from_slice(&m);
        b[6..12].copy_from_slice(&d);
        b[12..18].copy_from_slice(&k);
        b[18..24].copy_from_slice(&frame);
        Ok(b)
    }

    fn write_aux(&self, link: &Link, tail: &mut [f64]) {
        let aux = &self.manifest.aux;
        let mut put = |label: &str, values: &[f64]| {
            if let Some((off, size)) = aux.offset_of(label) {
                for (k, slot) in tail[off..off + size].iter_mut().enumerate() {
                    *slot = values.get(k).copied().unwrap_or(f64::NAN);
                }
            }
        };
        let i = |r| link.i(r) as f64;
        put(
            "diag_override",
            &[
                i(output_int::APPLIED_CMD_TYPE),
                i(output_int::OVERRIDE_STEPS),
            ],
        );
        let overruns = link.i(output_int::CYCLE_OVERRUNS);
        put(
            "diag_link",
            &[
                i(output_int::STALE_COUNT),
                link.dropped as f64,
                if overruns < 0 {
                    f64::NAN
                } else {
                    overruns as f64
                },
            ],
        );
        put(
            "diag_executed_cmd",
            &core::array::from_fn::<f64, 6, _>(|k| link.d(output_double::EXECUTED_CMD + k)),
        );
        put(
            "diag_filtered_wrench",
            &core::array::from_fn::<f64, 6, _>(|k| link.d(output_double::FILTERED_WRENCH + k)),
        );
        put(
            "diag_contact",
            &[
                link.d(output_double::CONTACT_DURATION),
                link.d(output_double::REFLEX_DURATION),
            ],
        );
        put("joint_temp", &link.arr6(link.out.temperature));
        put("joint_current", &link.arr6(link.out.current));
        put(
            "diag_config",
            &[
                i(output_int::CONTRACT_VERSION),
                i(output_int::CONFIG_ACK_SEQ),
                i(output_int::CONFIG_RESULT),
                i(output_int::CMD_FLAGS_ECHO),
            ],
        );
    }

    /// The state record of `link`'s current sample.
    fn fill_record(&self, link: &Link, state_buffer: &mut [f64]) -> Result<(), ArmError> {
        let mut s = CoreState::UNKNOWN;
        let o = link.out;
        for k in 0..DOF {
            s.q[k] = link.v(o.q, k);
            s.qd[k] = link.v(o.qd, k);
        }
        s.tcp_pose = convert::ur_to_pose7(&link.arr6(o.tcp_pose));
        s.tcp_twist = link.arr6(o.tcp_speed);
        s.wrench = link.arr6(o.tcp_force);
        s.in_contact = if link.d(output_double::CONTACT_DURATION) > 0.0 {
            1.0
        } else {
            0.0
        };
        s.io_digital_in = link.v(o.digital_in, 0);
        s.io_analog_in = [
            link.v(o.analog_in0, 0),
            link.v(o.analog_in1, 0),
            f64::NAN,
            f64::NAN,
        ];
        if let Some(scale) = link.scale {
            s.gripper_width = scale.counts_to_width(link.i(output_int::GRIPPER_ACTUAL));
            s.gripper_has_object = link.i(output_int::GRIPPER_OBJECT) as f64;
        }
        s.hw_timestamp = link.v(o.timestamp, 0);
        s.robot_mode = link.v(o.robot_mode, 0);
        s.fault_code = self.fault_code(link);
        s.native_reflex_fired = link.i(output_int::REFLEX_FIRED) as f64;
        s.receive_time = link.sample_at;
        s.cmd_timestamp_echo = link.echo_time(link.i(output_int::CMD_TIMESTAMP_ECHO));
        if self.has_gripper() {
            s.gripper_cmd_timestamp_echo =
                link.echo_time(link.i(output_int::GRIPPER_CMD_TIMESTAMP_ECHO));
        }
        s.speed_scaling = link.v(o.speed_scaling, 0);
        s.override_code = link.i(output_int::OVERRIDE_TYPE) as f64;
        s.wrench_valid = if link.i(output_int::FLAGS) & 1 != 0 {
            0.0
        } else {
            1.0
        };
        s.write_to(state_buffer)?;
        self.write_aux(link, &mut state_buffer[CoreState::LEN..]);
        Ok(())
    }

    fn fault_code(&self, link: &Link) -> f64 {
        let safety = link.v(link.out.safety_mode, 0) as i32;
        let stale_limit = (20.0 * self.time_slice()).max(0.05);
        let age = (self.clock)() - link.sample_at;
        let stale = age.is_nan() || age > stale_limit;
        match safety {
            safety_mode::PROTECTIVE_STOP
            | safety_mode::SAFEGUARD_STOP
            | safety_mode::AUTOMATIC_MODE_SAFEGUARD_STOP
            | safety_mode::SYSTEM_THREE_POSITION_ENABLING_STOP => return fault::PROTECTIVE_STOP,
            safety_mode::SYSTEM_EMERGENCY_STOP | safety_mode::ROBOT_EMERGENCY_STOP => {
                return fault::EMERGENCY_STOP
            }
            safety_mode::VIOLATION | safety_mode::FAULT => return fault::CONTROLLER,
            _ => {}
        }
        if link.v(link.out.robot_mode, 0) as i32 != super::dashboard::robot_mode::RUNNING {
            return fault::NOT_RUNNING;
        }
        if link.v(link.out.runtime_state, 0) as i32 != 2 || stale {
            return fault::LINK;
        }
        if link.i(output_int::CONTRACT_VERSION) != reg::CONTRACT_VERSION || link.config_nack {
            return fault::CONTRACT;
        }
        fault::OK
    }

    fn le_i32s(out: &mut [u8], values: &[i32]) -> Result<usize, ArmError> {
        if out.len() < 4 * values.len() {
            return Err(ArmError::BufferTooSmall);
        }
        for (k, v) in values.iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(4 * values.len())
    }
}

impl<V: UrVariant<MAX>, const MAX: usize> ArmDriver for UrDriver<V, MAX> {
    fn manifest(&self) -> &ArmManifest {
        &self.manifest
    }

    fn connect(&mut self) -> Result<(), ArmError> {
        if self.link.is_some() {
            return Ok(());
        }
        let r = self.connect_inner();
        if r.is_err() {
            self.close_link();
        }
        r
    }

    fn disconnect(&mut self) -> Result<(), ArmError> {
        if self.link.is_none() {
            return Ok(());
        }
        let stop = self.idle_until_still(Duration::from_secs(2));
        let unload = self.upload("no_op");
        std::thread::sleep(Duration::from_millis(100));
        self.close_link();
        if self.vendor.disconnect_power_off {
            self.dashboard()?
                .call("power off")
                .map_err(|_| ArmError::Fault("UR Dashboard `power off` failed"))?;
        }
        stop.and(unload)
    }

    /// One state record per RTDE output packet, oldest first (C5). Blocks
    /// for the first only when `deadline` is ahead of the clock.
    fn read_states(&mut self, buffer: &mut [f64], deadline: f64) -> Result<usize, ArmError> {
        let len = self.manifest.state_len();
        let capacity = buffer.len() / len.max(1);
        if capacity == 0 {
            return Err(ArmError::BufferTooSmall);
        }
        if self.link.is_none() {
            CoreState::UNKNOWN.write_to(&mut buffer[..len])?;
            return Ok(1);
        }
        let wait = deadline - (self.clock)();
        let mut first = (wait > 0.0).then(|| Instant::now() + Duration::from_secs_f64(wait));
        let blocking = first.is_some();
        let mut n = 0;
        while n < capacity {
            if !self.link()?.poll(first.take())? {
                break;
            }
            let link = self
                .link
                .as_ref()
                .ok_or(ArmError::Fault("UR driver is not connected"))?;
            self.fill_record(link, &mut buffer[n * len..(n + 1) * len])?;
            n += 1;
        }
        if n == 0 && blocking {
            return Err(ArmError::Timeout);
        }
        Ok(n)
    }

    fn write_command(&mut self, cmd_buffer: &[f64]) -> Result<(), ArmError> {
        if cmd_buffer.len() < self.manifest.command_len() {
            return Err(ArmError::BufferTooSmall);
        }
        let cmd = CoreCommand::read_from(cmd_buffer)?;
        let mode = cmd.active_mode().unwrap_or(ActiveMode::Idle);
        if mode != ActiveMode::Idle && !self.manifest.supports_mode(mode) {
            return Err(ArmError::NotSupported);
        }
        let watchdog = self.watchdog_cycles();
        let has_gripper = self.has_gripper();

        // Motion registers.
        let mut target = [0.0; 6];
        let mut ff = [0.0; 6];
        let mut bias = [0.0; 6];
        let nonfinite = || ArmError::from(ModelError::NonFinite);
        let (kind, adm) = match mode {
            ActiveMode::Idle => (cmd_type::STOP, None),
            ActiveMode::JointPos => {
                target = finite6(&cmd.target_q).ok_or_else(nonfinite)?;
                ff = or_zero6(&cmd.target_qd);
                (cmd_type::SERVO_J, None)
            }
            ActiveMode::JointVel => {
                target = finite6(&cmd.target_qd).ok_or_else(nonfinite)?;
                (cmd_type::SPEEDJ, None)
            }
            ActiveMode::CartesianPose => {
                if !cmd.target_pose.iter().all(|v| v.is_finite()) {
                    return Err(nonfinite());
                }
                target = convert::pose7_to_ur(&cmd.target_pose);
                ff = or_zero6(&cmd.target_twist);
                (cmd_type::SERVO_L, None)
            }
            ActiveMode::CartesianTwist => {
                target = finite6(&cmd.target_twist).ok_or_else(nonfinite)?;
                (cmd_type::SPEEDL, None)
            }
            ActiveMode::CartesianWrench => {
                bias = finite6(&cmd.target_wrench).ok_or_else(nonfinite)?;
                ff = or_zero6(&cmd.target_twist);
                (cmd_type::WRENCH, Some(Self::admittance_block(&cmd, false)?))
            }
            ActiveMode::CartesianAdmittance => {
                if !cmd.target_pose.iter().all(|v| v.is_finite()) {
                    return Err(nonfinite());
                }
                target = convert::pose7_to_ur(&cmd.target_pose);
                ff = or_zero6(&cmd.target_twist);
                bias = or_zero6(&cmd.target_wrench);
                (
                    cmd_type::ADMITTANCE,
                    Some(Self::admittance_block(&cmd, true)?),
                )
            }
            _ => return Err(ArmError::NotSupported),
        };

        // Config acks are checked against the last sample `read_states`
        // delivered; nothing is read here.
        let link = self.link()?;
        link.next_cmd_time = cmd.cmd_timestamp;
        link.next_hw_timestamp = cmd.hw_timestamp;

        // Fixed ints (every packet).
        link.values[ii(input_int::REFLEX_ACTION)] =
            convert::reflex_action_to_wire(cmd.reflex_action_code) as f64;
        link.values[ii(input_int::WATCHDOG_CYCLES)] = watchdog as f64;
        if has_gripper {
            if let Some(scale) = link.scale {
                if let Some(c) = scale.command(
                    cmd.gripper_target_width,
                    cmd.gripper_target_speed,
                    cmd.gripper_max_force,
                ) {
                    link.gripper = c;
                }
            }
        }
        for k in 0..3 {
            link.values[ii(input_int::GRIPPER_POSITION) + k] = link.gripper[k] as f64;
        }
        link.values[ii(input_int::CMD_FLAGS)] = link.flags as f64;

        // I/O through the standard RTDE fields.
        let (mut std_mask, mut std_val, mut conf_mask, mut conf_val) = (0.0, 0.0, 0.0, 0.0);
        if cmd.io_digital_out_mask.is_finite() && cmd.io_digital_out_state.is_finite() {
            let mask = cmd.io_digital_out_mask.max(0.0) as u64;
            let state = cmd.io_digital_out_state.max(0.0) as u64;
            std_mask = (mask & 0xff) as f64;
            std_val = (state & 0xff) as f64;
            conf_mask = ((mask >> 8) & 0xff) as f64;
            conf_val = ((state >> 8) & 0xff) as f64;
        }
        link.values[IN_STD_MASK] = std_mask;
        link.values[IN_STD_VALUE] = std_val;
        link.values[IN_CONF_MASK] = conf_mask;
        link.values[IN_CONF_VALUE] = conf_val;
        let mut analog_mask = 0.0;
        for k in 0..2 {
            let v = cmd.io_analog_out[k];
            if v.is_finite() {
                analog_mask += f64::from(1u8 << k);
                link.values[IN_ANALOG0 + k] = (v / 10.0).clamp(0.0, 1.0);
            }
        }
        link.values[IN_ANALOG_MASK] = analog_mask;
        link.values[IN_ANALOG_TYPE] = 3.0;

        // A pending config block is resent until acknowledged; the script
        // extrapolates the motion meanwhile (D8). Idle preempts it.
        if let Some(p) = link.pending {
            if let Some(result) = link.ack(p.seq) {
                link.pending = None;
                link.config_nack = result != config_result::OK;
            } else if kind != cmd_type::STOP && p.since.elapsed() < Duration::from_secs(1) {
                link.config_values(p.block, &p.payload, p.seq);
                return link.send();
            } else {
                link.pending = None;
            }
        }
        if let Some(b) = adm {
            if self.shadow.admittance != Some(b) {
                self.shadow.admittance = Some(b);
                let link = self
                    .link
                    .as_mut()
                    .ok_or(ArmError::Fault("UR driver is not connected"))?;
                link.config_seq += 1;
                let p = PendingConfig {
                    block: block::ADMITTANCE,
                    payload: b,
                    seq: link.config_seq,
                    since: Instant::now(),
                };
                link.pending = Some(p);
                link.config_values(p.block, &p.payload, p.seq);
                return link.send();
            }
        }

        let link = self
            .link
            .as_mut()
            .ok_or(ArmError::Fault("UR driver is not connected"))?;
        link.values[ii(input_int::CMD_TYPE)] = kind as f64;
        let thresholds: [f64; 6] =
            core::array::from_fn(|k| convert::threshold_to_wire(cmd.reflex_threshold[k]));
        for k in 0..6 {
            link.values[id(input_double::TARGET) + k] = target[k];
            link.values[id(input_double::FEEDFORWARD) + k] = ff[k];
            link.values[id(input_double::WRENCH_BIAS) + k] = bias[k];
            link.values[id(input_double::REFLEX_THRESHOLD) + k] = thresholds[k];
        }
        link.send()
    }

    fn arm(&self) -> &dyn ArmMath {
        &self.arm
    }

    fn arm_mut(&mut self) -> &mut dyn ArmMath {
        &mut self.arm
    }

    fn set_payload_native(&mut self, payload: &Payload) -> Result<(), ArmError> {
        let mut b = self.shadow.payload_tcp_gravity;
        b[0] = payload.mass;
        b[1..4].copy_from_slice(&payload.com);
        b[4..10].copy_from_slice(&convert::inertia_to_ur(&payload.inertia));
        self.apply_block1(b)
    }

    fn set_tcp_offset_native(&mut self, pose: &[f64; 7]) -> Result<(), ArmError> {
        let mut b = self.shadow.payload_tcp_gravity;
        b[10..16].copy_from_slice(&convert::pose7_to_ur(pose));
        self.apply_block1(b)
    }

    fn set_gravity_native(&mut self, gravity: &[f64; 3]) -> Result<(), ArmError> {
        let mut b = self.shadow.payload_tcp_gravity;
        b[16..19].copy_from_slice(&convert::gravity_to_ur(gravity));
        self.apply_block1(b)
    }

    fn clear_faults(&mut self) -> Result<(), ArmError> {
        let mut dash = self.dashboard()?;
        let _ = dash.call("close safety popup");
        let safety = match self.link.as_mut() {
            Some(link) => {
                link.next_sample(self.options.timeout)?;
                link.v(link.out.safety_mode, 0) as i32
            }
            None => safety_mode::NORMAL,
        };
        if safety == safety_mode::PROTECTIVE_STOP {
            let r = dash
                .call("unlock protective stop")
                .map_err(|_| ArmError::Fault("UR Dashboard query failed"))?;
            if !r.to_ascii_lowercase().contains("releasing") {
                return Err(ArmError::Fault(
                    "UR refused to unlock the protective stop (wait 5 s after the stop)",
                ));
            }
        }
        let mode = dash
            .robot_mode()
            .map_err(|_| ArmError::Fault("UR Dashboard query failed"))?;
        if mode != "RUNNING" {
            dash.power_up(Duration::from_secs(30))
                .map_err(ArmError::Fault)?;
        }
        if self.link.is_none() {
            return self.connect();
        }
        let link = self.link()?;
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            link.next_sample(Duration::from_millis(100))?;
            let s = link.v(link.out.safety_mode, 0) as i32;
            if s == safety_mode::NORMAL || s == safety_mode::REDUCED {
                break;
            }
            if Instant::now() >= deadline {
                return Err(ArmError::Fault("UR safety mode did not return to normal"));
            }
        }
        if link.v(link.out.runtime_state, 0) as i32 != 2
            || link.i(output_int::CONTRACT_VERSION) != reg::CONTRACT_VERSION
        {
            self.start_script()?;
        }
        if let Some(link) = self.link.as_mut() {
            link.config_nack = false;
        }
        Ok(())
    }

    fn handle_vendor_command(
        &mut self,
        name: &str,
        payload: &[u8],
        response: &mut [u8],
    ) -> Result<usize, ArmError> {
        match name {
            "tare" => self
                .flag_handshake(
                    flags::TARE,
                    |l| {
                        let echo = l.i(output_int::CMD_FLAGS_ECHO);
                        if echo & flags::TARE_REFUSED != 0 {
                            Some(Err(ArmError::Fault(
                                "UR refused to tare: arm not at standstill",
                            )))
                        } else {
                            (echo & flags::TARE != 0).then_some(Ok(()))
                        }
                    },
                    Duration::from_secs(1),
                )
                .map(|_| 0),
            "gripper_calibrate" => {
                if !self.has_gripper() {
                    return Err(ArmError::NotSupported);
                }
                let mut counts = [0i32; 2];
                self.flag_handshake(
                    flags::GRIPPER_CALIBRATE,
                    |l| (l.i(output_int::GRIPPER_CALIBRATED) == 1).then_some(Ok(())),
                    Duration::from_secs(20),
                )?;
                if let Some(link) = self.link.as_ref() {
                    counts = [
                        link.i(output_int::GRIPPER_OPEN_COUNTS),
                        link.i(output_int::GRIPPER_CLOSED_COUNTS),
                    ];
                }
                let scale = self.gripper_scale(counts[0], counts[1]);
                if let Some(link) = self.link.as_mut() {
                    link.scale = scale;
                }
                Self::le_i32s(response, &counts)
            }
            "force_detection" => {
                let v = le_f64s::<8>(payload)?;
                self.send_config(block::FORCE_DETECTION, &v).map(|_| 0)
            }
            "limits" => {
                let v = le_f64s::<16>(payload)?;
                self.send_config(block::LIMITS, &v).map(|_| 0)
            }
            "admittance" => {
                let v = le_f64s::<24>(payload)?;
                self.send_config(block::ADMITTANCE, &v)?;
                self.shadow.admittance = Some(v);
                Ok(0)
            }
            "test_wrench" => {
                let v = le_f64s::<6>(payload)?;
                self.send_config(block::TEST_INJECTION, &v).map(|_| 0)
            }
            "dashboard" => {
                let cmd = core::str::from_utf8(payload)
                    .map_err(|_| ArmError::Fault("dashboard command is not UTF-8"))?;
                let reply = self
                    .dashboard()?
                    .call(cmd.trim())
                    .map_err(|_| ArmError::Fault("UR Dashboard query failed"))?;
                let bytes = reply.as_bytes();
                if response.len() < bytes.len() {
                    return Err(ArmError::BufferTooSmall);
                }
                response[..bytes.len()].copy_from_slice(bytes);
                Ok(bytes.len())
            }
            "contract_version" => {
                let v = match self.link.as_mut() {
                    Some(link) => {
                        link.refresh()?;
                        link.i(output_int::CONTRACT_VERSION)
                    }
                    None => reg::CONTRACT_VERSION,
                };
                Self::le_i32s(response, &[v])
            }
            _ => Err(ArmError::NotSupported),
        }
    }
}

impl<V: UrVariant<MAX>, const MAX: usize> UrDriver<V, MAX> {
    /// Block 1 with every value checked; while disconnected it is kept for
    /// `connect`.
    fn apply_block1(&mut self, b: [f64; 19]) -> Result<(), ArmError> {
        if !b.iter().all(|v| v.is_finite()) {
            return Err(ModelError::NonFinite.into());
        }
        if b[0] < 0.0 {
            return Err(ModelError::InvalidPayload.into());
        }
        if self.link.is_none() {
            self.shadow.payload_tcp_gravity = b;
            self.startup_block1 = true;
            return Ok(());
        }
        self.send_config(block::PAYLOAD_TCP_GRAVITY, &b)?;
        self.shadow.payload_tcp_gravity = b;
        Ok(())
    }
}

impl<V: UrVariant<MAX>, const MAX: usize> Drop for UrDriver<V, MAX> {
    fn drop(&mut self) {
        self.close_link();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_parse() {
        let o = UrOptions::parse(b"host=10.0.0.2; test_injection=true\ntimeout_ms=500").unwrap();
        assert_eq!(o.host, "10.0.0.2");
        assert!(o.test_injection);
        assert!(o.power_on);
        assert_eq!(o.timeout, Duration::from_millis(500));
        assert_eq!(o.control_freq_hz, None);
        assert_eq!(
            UrOptions::parse(b"control_freq_hz=125")
                .unwrap()
                .control_freq_hz,
            Some(125)
        );
        assert!(UrOptions::parse(b"control_freq_hz=fast").is_err());
        assert_eq!(UrOptions::parse(b"").unwrap(), UrOptions::default());
        assert!(UrOptions::parse(b"bogus=1").is_err());
    }

    #[test]
    fn layouts_match_the_register_table() {
        assert_eq!(input_names().len(), IN_SLOTS);
        assert_eq!(
            input_names()[ii(input_int::CONFIG_SEQ)],
            "input_int_register_33"
        );
        assert_eq!(
            input_names()[ii(input_int::HW_TIMESTAMP)],
            "input_int_register_34"
        );
        assert_eq!(
            input_names()[id(input_double::REFLEX_THRESHOLD)],
            "input_double_register_42"
        );
        assert_eq!(input_names()[IN_ANALOG0], "standard_analog_output_0");
        let out = output_names();
        assert!(out.contains(&"output_int_register_43".to_string()));
        assert!(out.contains(&"output_double_register_37".to_string()));
    }
}
