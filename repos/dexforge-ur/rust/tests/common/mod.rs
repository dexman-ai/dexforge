//! Shared by the `ursim` and `hardware` test targets: a command / state loop
//! around any [`ArmDriver`] that runs like dexzero's executor, and command
//! builders.
#![allow(dead_code)]

use std::time::{Duration, Instant};

use dexhal::math::{ActiveMode, ArmDriver, CoreCommand, CoreState, CoreStateView, Timing};

/// The controller's cycle (UR RTDE: 500 Hz).
pub const PERIOD: Duration = Duration::from_millis(2);
/// No sample for this long fails the test (s).
const LINK_LOST: f64 = 1.0;

pub struct Rig<D: ArmDriver> {
    pub d: D,
    /// Newest state record.
    pub buf: Vec<f64>,
    scratch: Vec<f64>,
    /// `buf` holds a record.
    fresh: bool,
    pub cmd: Vec<f64>,
    /// Write a command every `every` controller cycles (waypoint mode:
    /// 500 / hz); the loop still ticks on every cycle.
    pub every: u32,
    /// `latency.timing: state_paced`: tick on controller samples (as
    /// dexzero's `state_paced_loop`), not on a host timer.
    paced: bool,
    /// Controller time of the next tick and the next write (`NAN` = the
    /// first sample starts the cadence).
    next_tick: f64,
    next_write: f64,
    /// Host timer of the `kernel_clock` loop.
    next: Instant,
    /// Time origins of [`Rig::t`]: controller and host.
    hw0: f64,
    host0: Instant,
    /// Ticks that came after samples for one or more ticks were missed, or
    /// that found no sample within two periods (dexzero's overruns).
    pub late: u32,
    /// Writes that came one or more write periods late.
    pub late_writes: u32,
    /// Record transport events into [`Rig::events`] (diagnostics).
    pub log: bool,
    /// `[kind, a, b, c, d]`, times on `perf_counter` (s):
    /// [`EV_READ`] `[_, call, return, requested wait, records (−1 timeout)]`,
    /// [`EV_RECORD`] `[_, read return, hw_timestamp, receive_time, 0]`,
    /// [`EV_WRITE`] `[_, call, return, 0, 0]`.
    pub events: Vec<[f64; 5]>,
}

pub const EV_READ: f64 = 0.0;
pub const EV_RECORD: f64 = 1.0;
pub const EV_WRITE: f64 = 2.0;

/// Whether the sample at controller time `hw` starts a tick, ticks every
/// `dt` of controller time; dexzero's `paced_tick`. `next_hw` is the next
/// tick's time (`NAN` before the first); a sample without a timestamp always
/// ticks. `None` = not this sample, `Some(late)` = tick.
pub fn paced_tick(hw: f64, next_hw: &mut f64, dt: f64) -> Option<bool> {
    if !hw.is_finite() {
        return Some(false);
    }
    if !next_hw.is_finite() {
        *next_hw = hw + dt;
        return Some(false);
    }
    if hw < *next_hw - 0.1 * dt {
        return None;
    }
    *next_hw += dt;
    if *next_hw <= hw {
        // Resume the cadence from this sample.
        *next_hw = hw + dt;
        return Some(true);
    }
    Some(false)
}

impl<D: ArmDriver> Rig<D> {
    pub fn new(d: D) -> Self {
        let buf = vec![f64::NAN; d.manifest().state_len()];
        let cmd = vec![f64::NAN; d.manifest().command_len()];
        let paced = d.manifest().timing == Timing::StatePaced;
        Rig {
            d,
            scratch: buf.clone(),
            buf,
            fresh: false,
            cmd,
            every: 1,
            paced,
            next_tick: f64::NAN,
            next_write: f64::NAN,
            next: Instant::now(),
            hw0: f64::NAN,
            host0: Instant::now(),
            late: 0,
            late_writes: 0,
            log: false,
            events: Vec::new(),
        }
    }

    /// Read until `deadline` (host clock, `0` = non-blocking) for at least
    /// one new record, then drain the rest; `buf` ends on the newest.
    /// Whether a record arrived.
    fn ingest(&mut self, deadline: f64) -> bool {
        let mut got = false;
        // Bounded: a disconnected driver returns an UNKNOWN record every call.
        for _ in 0..1024 {
            let wait = if got { 0.0 } else { deadline };
            let call = dexhal_plugin::perf_counter();
            let r = self.d.read_states(&mut self.scratch, wait);
            if self.log {
                let ret = dexhal_plugin::perf_counter();
                let n = match r {
                    Ok(n) => n as f64,
                    _ => -1.0,
                };
                let req = if wait > 0.0 { wait - call } else { 0.0 };
                self.events.push([EV_READ, call, ret, req, n]);
                let len = self.buf.len();
                for k in 0..n.max(0.0) as usize {
                    let s = CoreStateView::new(&self.scratch[k * len..(k + 1) * len]).unwrap();
                    self.events
                        .push([EV_RECORD, ret, s.hw_timestamp(), s.receive_time(), 0.0]);
                }
            }
            match r {
                Ok(0) | Err(dexhal::math::ArmError::Timeout) => break,
                Ok(n) => {
                    let len = self.buf.len();
                    self.buf
                        .copy_from_slice(&self.scratch[(n - 1) * len..n * len]);
                    self.fresh = true;
                    got = true;
                }
                Err(e) => panic!("read_states: {e:?}"),
            }
        }
        got
    }

    /// The newest state: drains every pending record without waiting, and
    /// blocks (up to 1 s) only before the first.
    pub fn state(&mut self) -> CoreState {
        let deadline = if self.fresh {
            0.0
        } else {
            dexhal_plugin::perf_counter() + LINK_LOST
        };
        self.ingest(deadline);
        CoreState::read_from(&self.buf).unwrap()
    }

    /// Wait for the next tick and return its state. `state_paced`: block for
    /// controller samples until one starts a tick; a wait of two periods
    /// without a sample counts as late, [`LINK_LOST`] fails. `kernel_clock`:
    /// a host timer at [`PERIOD`], then drain.
    fn tick(&mut self) -> CoreState {
        if !self.paced {
            self.next += PERIOD;
            while Instant::now() < self.next {
                std::hint::spin_loop();
            }
            return self.state();
        }
        let dt = PERIOD.as_secs_f64();
        let mut silent = 0.0;
        loop {
            let wait = 2.0 * dt;
            if !self.ingest(dexhal_plugin::perf_counter() + wait) {
                self.late += 1;
                silent += wait;
                assert!(silent < LINK_LOST, "no controller sample for {LINK_LOST} s");
                continue;
            }
            let hw = self.clock();
            match paced_tick(hw, &mut self.next_tick, dt) {
                None => continue,
                Some(late) => {
                    self.late += late as u32;
                    return CoreState::read_from(&self.buf).unwrap();
                }
            }
        }
    }

    /// The loop's clock: the newest record's controller time when paced,
    /// host time otherwise (s).
    fn clock(&self) -> f64 {
        if self.paced {
            CoreStateView::new(&self.buf).unwrap().hw_timestamp()
        } else {
            dexhal_plugin::perf_counter()
        }
    }

    /// Start a run: reset the cadence, wait for a tick and take its time as
    /// `t = 0` of [`Rig::t`].
    pub fn start(&mut self) -> CoreState {
        self.next_tick = f64::NAN;
        self.next_write = f64::NAN;
        self.next = Instant::now();
        let s = self.tick();
        self.hw0 = s.hw_timestamp;
        self.host0 = Instant::now();
        s
    }

    /// Time since [`Rig::start`] of a tick's state (s): controller time when
    /// paced (as dexzero's tick time), host time otherwise.
    pub fn t(&self, s: &CoreState) -> f64 {
        if self.paced && s.hw_timestamp.is_finite() && self.hw0.is_finite() {
            s.hw_timestamp - self.hw0
        } else {
            self.host0.elapsed().as_secs_f64()
        }
    }

    /// One tick: write `cmd` (computed from the last tick's state, whose
    /// `hw_timestamp` it carries unless set) now, on every `every`-th
    /// controller cycle, then wait for the next tick.
    pub fn cycle(&mut self, cmd: &CoreCommand) -> CoreState {
        let hw = self.clock();
        let write_dt = self.every.max(1) as f64 * PERIOD.as_secs_f64();
        let write = if self.every <= 1 {
            Some(false)
        } else {
            paced_tick(hw, &mut self.next_write, write_dt)
        };
        if let Some(late) = write {
            self.late_writes += late as u32;
            // As the kernel: the controller time of the state it came from (WI-39).
            let mut cmd = *cmd;
            if !cmd.hw_timestamp.is_finite() {
                cmd.hw_timestamp = CoreStateView::new(&self.buf).unwrap().hw_timestamp();
            }
            cmd.write_to(&mut self.cmd).unwrap();
            let call = dexhal_plugin::perf_counter();
            self.d.write_command(&self.cmd).expect("write_command");
            if self.log {
                let ret = dexhal_plugin::perf_counter();
                self.events.push([EV_WRITE, call, ret, 0.0, 0.0]);
            }
        }
        self.tick()
    }

    /// Stream `f(t, state)` for `secs` of [`Rig::t`]; returns the last state.
    pub fn run(
        &mut self,
        secs: f64,
        mut f: impl FnMut(f64, &CoreState) -> CoreCommand,
    ) -> CoreState {
        let mut s = self.start();
        loop {
            let t = self.t(&s);
            if t >= secs {
                return s;
            }
            let c = f(t, &s);
            s = self.cycle(&c);
        }
    }

    pub fn aux(&self, label: &str) -> Vec<f64> {
        let (off, n) = self.d.manifest().aux.offset_of(label).expect(label);
        self.buf[CoreState::LEN + off..CoreState::LEN + off + n].to_vec()
    }

    pub fn idle(&mut self, secs: f64) -> CoreState {
        self.run(secs, |_, _| CoreCommand::IDLE)
    }

    pub fn vendor(
        &mut self,
        name: &str,
        payload: &[u8],
    ) -> Result<Vec<u8>, dexhal::math::ArmError> {
        let mut out = vec![0u8; 256];
        let n = self.d.handle_vendor_command(name, payload, &mut out)?;
        out.truncate(n);
        Ok(out)
    }
}

pub fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn joint_vel(qd: [f64; 6]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::JointVel.code();
    c.target_qd[..6].copy_from_slice(&qd[..6]);
    c
}

pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

pub const NAN6: [f64; 6] = [f64::NAN; 6];
pub const NAN7: [f64; 7] = [f64::NAN; 7];

/// Quaternion product `a ⊗ b`, `[x, y, z, w]`.
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

pub fn quat(p: &[f64; 7]) -> [f64; 4] {
    [p[3], p[4], p[5], p[6]]
}

/// Rotation angle between the orientations of two poses (rad).
pub fn angle_between(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    let d = (0..4)
        .map(|k| a[3 + k] * b[3 + k])
        .sum::<f64>()
        .abs()
        .min(1.0);
    2.0 * d.acos()
}

/// `pose` rotated by `angle` about base z (about its own position).
pub fn rotated_z(pose: &[f64; 7], angle: f64) -> [f64; 7] {
    let (s, c) = (angle / 2.0).sin_cos();
    let q = qmul([0.0, 0.0, s, c], quat(pose));
    [pose[0], pose[1], pose[2], q[0], q[1], q[2], q[3]]
}

pub fn dist3(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Smooth 0 → 1 profile over `dur` and its time derivative.
pub fn ramp(t: f64, dur: f64) -> (f64, f64) {
    use std::f64::consts::PI;
    if t >= dur {
        return (1.0, 0.0);
    }
    let a = t / dur;
    (0.5 - 0.5 * (PI * a).cos(), 0.5 * PI / dur * (PI * a).sin())
}

#[derive(Clone, Copy)]
pub struct Gains {
    pub m: [f64; 6],
    pub d: [f64; 6],
    pub k: [f64; 6],
}

/// Critically damped translation (10 kg, 200 N·s/m, 1000 N/m) and rotation.
pub fn gains(k_lin: f64) -> Gains {
    Gains {
        m: [10.0, 10.0, 10.0, 0.5, 0.5, 0.5],
        d: [200.0, 200.0, 200.0, 10.0, 10.0, 10.0],
        k: [k_lin, k_lin, k_lin, 50.0, 50.0, 50.0],
    }
}

pub fn admittance(target: [f64; 7], g: Gains, frame: [f64; 7], f_virt: [f64; 6]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::CartesianAdmittance.code();
    c.target_pose = target;
    c.target_twist = NAN6;
    c.target_wrench = f_virt;
    c.task_mass_m = g.m;
    c.task_damping_b = g.d;
    c.task_stiffness_k = g.k;
    c.task_frame = frame;
    c
}

pub fn joint_pos(q: &[f64], qd: &[f64]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::JointPos.code();
    c.target_q[..6].copy_from_slice(&q[..6]);
    c.target_qd[..6].copy_from_slice(&qd[..6]);
    c
}

pub fn twist(tw: [f64; 6]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::CartesianTwist.code();
    c.target_twist = tw;
    c
}

pub fn cart_pose(p: [f64; 7]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::CartesianPose.code();
    c.target_pose = p;
    c
}

/// Smooth JointPos move to `home`.
pub fn go_home<D: ArmDriver>(rig: &mut Rig<D>, home: &[f64]) {
    let start = rig.idle(0.1).q;
    let s = rig.run(3.0, |t, _| {
        let (w, _) = ramp(t, 2.5);
        joint_pos(
            &core::array::from_fn::<f64, 6, _>(|k| start[k] + (home[k] - start[k]) * w),
            &[0.0; 6],
        )
    });
    assert!(
        max_abs(&core::array::from_fn::<f64, 6, _>(|k| s.q[k] - home[k])) < 2e-3,
        "back home"
    );
    rig.idle(0.3);
}
