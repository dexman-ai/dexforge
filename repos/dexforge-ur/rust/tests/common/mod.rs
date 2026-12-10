//! Shared by the `ursim` and `hardware` test targets: a 2 ms command / state
//! loop around any [`ArmDriver`] and command builders.
#![allow(dead_code)]

use std::time::{Duration, Instant};

use dexhal::math::{ActiveMode, ArmDriver, CoreCommand, CoreState};

pub const PERIOD: Duration = Duration::from_millis(2);

pub struct Rig<D: ArmDriver> {
    pub d: D,
    pub buf: Vec<f64>,
    pub cmd: Vec<f64>,
    pub next: Instant,
    /// Write a command every `every` 2 ms ticks (state is read every tick).
    pub every: u32,
    pub tick: u32,
}

impl<D: ArmDriver> Rig<D> {
    pub fn new(d: D) -> Self {
        let buf = vec![f64::NAN; d.manifest().state_len()];
        let cmd = vec![f64::NAN; d.manifest().command_len()];
        Rig {
            d,
            buf,
            cmd,
            next: Instant::now(),
            every: 1,
            tick: 0,
        }
    }

    pub fn state(&mut self) -> CoreState {
        self.d.read_state(&mut self.buf).expect("read_state");
        CoreState::read_from(&self.buf).unwrap()
    }

    pub fn aux(&self, label: &str) -> Vec<f64> {
        let (off, n) = self.d.manifest().aux.offset_of(label).expect(label);
        self.buf[CoreState::LEN + off..CoreState::LEN + off + n].to_vec()
    }

    /// One 2 ms cycle: read, command (every `every` ticks), pace.
    pub fn cycle(&mut self, cmd: &CoreCommand) -> CoreState {
        let s = self.state();
        if self.tick % self.every == 0 {
            cmd.write_to(&mut self.cmd).unwrap();
            self.d.write_command(&self.cmd).expect("write_command");
        }
        self.tick = self.tick.wrapping_add(1);
        self.next += PERIOD;
        while Instant::now() < self.next {
            std::hint::spin_loop();
        }
        s
    }

    /// Stream `f(t, state)` for `secs`; returns the last state.
    pub fn run(
        &mut self,
        secs: f64,
        mut f: impl FnMut(f64, &CoreState) -> CoreCommand,
    ) -> CoreState {
        self.next = Instant::now();
        self.tick = 0;
        let t0 = Instant::now();
        let mut s = self.state();
        while t0.elapsed().as_secs_f64() < secs {
            let c = f(t0.elapsed().as_secs_f64(), &s);
            s = self.cycle(&c);
        }
        self.state()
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

pub fn admittance(target: [f64; 7], g: Gains, frame: [f64; 7], bias: [f64; 6]) -> CoreCommand {
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::CartesianAdmittance.code();
    c.target_pose = target;
    c.target_twist = NAN6;
    c.target_wrench = bias;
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
