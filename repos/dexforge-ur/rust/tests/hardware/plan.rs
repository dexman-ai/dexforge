//! Reference paths, relative to the start state, and their preflight check
//! on the host model: every sample must keep a joint-limit margin, stay clear
//! of the elbow, wrist and shoulder singularities, keep the TCP above the
//! table, and (Cartesian paths) have a continuous IK solution.

use std::f64::consts::{PI, TAU};

use super::common::{qmul, ramp, rotated_z};
use dexhal::math::{ArmDriver, IkKind, MAX_DOF};

pub type Limits = [(f64, f64); 6];

/// Distance kept from every joint limit (rad).
pub const JOINT_MARGIN: f64 = 0.3;
/// |sin| of the elbow (joint 3) and wrist 2 (joint 5) angles: ≥ ~14°.
pub const SIN_MIN: f64 = 0.25;
/// Smallest singular value of the base Jacobian (linear rows in m/rad):
/// catches the shoulder singularity (wrist centre near the base axis).
pub const SIGMA_MIN: f64 = 0.02;
/// Path sampling for the preflight (s).
const STEP: f64 = 0.02;
/// Largest joint change between preflight samples on a Cartesian path (rad).
const MAX_JUMP: f64 = 0.2;

pub fn z_min() -> f64 {
    std::env::var("UR_HW_MIN_Z")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.10)
}

pub fn pad(q: &[f64; 6]) -> [f64; MAX_DOF] {
    core::array::from_fn(|k| if k < 6 { q[k] } else { 0.0 })
}

type JointFn = Box<dyn Fn(f64) -> ([f64; 6], [f64; 6])>;
type CartFn = Box<dyn Fn(f64) -> ([f64; 7], [f64; 6])>;

/// Joint positions and velocities at `t`.
pub struct JointPath {
    pub name: &'static str,
    pub dur: f64,
    pub f: JointFn,
}

/// TCP pose and twist (base axes) at `t`.
pub struct CartPath {
    pub name: &'static str,
    pub dur: f64,
    pub f: CartFn,
}

// --- joint paths ---------------------------------------------------------------

/// Every joint `q0 + a sin(2π w(t))`: out, back through q0, and back.
pub fn joint_wave(q0: [f64; 6], a: [f64; 6], dur: f64) -> JointPath {
    JointPath {
        name: "wave",
        dur,
        f: Box::new(move |t| {
            let (w, dw) = ramp(t, dur);
            let (s, c) = (TAU * w).sin_cos();
            (
                core::array::from_fn(|k| q0[k] + a[k] * s),
                core::array::from_fn(|k| a[k] * TAU * dw * c),
            )
        }),
    }
}

/// A circle of radius `r` in the plane of joints `i` and `j`, through q0,
/// centred at q0 - r eᵢ (`r` < 0: the mirrored circle, joint `i` increasing).
pub fn joint_circle(q0: [f64; 6], i: usize, j: usize, r: f64, dur: f64) -> JointPath {
    JointPath {
        name: "circle",
        dur,
        f: Box::new(move |t| {
            let (w, dw) = ramp(t, dur);
            let (s, c) = (TAU * w).sin_cos();
            let (mut q, mut qd) = (q0, [0.0; 6]);
            q[i] += r * (c - 1.0);
            q[j] += r * s;
            qd[i] = -r * TAU * dw * s;
            qd[j] = r * TAU * dw * c;
            (q, qd)
        }),
    }
}

// --- Cartesian paths -------------------------------------------------------------

fn offset(p0: &[f64; 7], d: [f64; 3]) -> [f64; 7] {
    let mut p = *p0;
    for k in 0..3 {
        p[k] += d[k];
    }
    p
}

fn axpy(a: f64, u: [f64; 3], b: f64, v: [f64; 3]) -> [f64; 3] {
    core::array::from_fn(|k| a * u[k] + b * v[k])
}

/// A square of side `side` in the plane (u, v) with a corner at p0, each
/// edge a rest-to-rest move of `dur / 4`; orientation held.
pub fn square(p0: [f64; 7], u: [f64; 3], v: [f64; 3], side: f64, dur: f64) -> CartPath {
    const CORNERS: [(f64, f64); 5] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];
    let edge = dur / 4.0;
    CartPath {
        name: "square",
        dur,
        f: Box::new(move |t| {
            let e = ((t / edge).floor().max(0.0) as usize).min(3);
            let (w, dw) = ramp(t - e as f64 * edge, edge);
            let (a, b) = (CORNERS[e], CORNERS[e + 1]);
            let (x, y) = (a.0 + (b.0 - a.0) * w, a.1 + (b.1 - a.1) * w);
            let (vx, vy) = ((b.0 - a.0) * dw, (b.1 - a.1) * dw);
            let lin = axpy(side * vx, u, side * vy, v);
            (
                offset(&p0, axpy(side * x, u, side * y, v)),
                [lin[0], lin[1], lin[2], 0.0, 0.0, 0.0],
            )
        }),
    }
}

/// A circle of radius `r` in the plane (u, v) through p0, centre p0 - r u.
pub fn circle(p0: [f64; 7], u: [f64; 3], v: [f64; 3], r: f64, dur: f64) -> CartPath {
    CartPath {
        name: "circle",
        dur,
        f: Box::new(move |t| {
            let (w, dw) = ramp(t, dur);
            let (s, c) = (TAU * w).sin_cos();
            let lin = axpy(-r * TAU * dw * s, u, r * TAU * dw * c, v);
            (
                offset(&p0, axpy(r * (c - 1.0), u, r * s, v)),
                [lin[0], lin[1], lin[2], 0.0, 0.0, 0.0],
            )
        }),
    }
}

/// The tool rotated about base z by `a sin(2π w(t))`, position held.
pub fn rotation_z(p0: [f64; 7], a: f64, dur: f64) -> CartPath {
    CartPath {
        name: "rotation",
        dur,
        f: Box::new(move |t| {
            let (w, dw) = ramp(t, dur);
            let (s, c) = (TAU * w).sin_cos();
            (
                rotated_z(&p0, a * s),
                [0.0, 0.0, 0.0, 0.0, 0.0, a * TAU * dw * c],
            )
        }),
    }
}

// --- pose algebra ([x, y, z, qx, qy, qz, qw]) ------------------------------------

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[0], q[1], q[2]];
    let t = cross(u, v).map(|x| 2.0 * x);
    let ut = cross(u, t);
    core::array::from_fn(|k| v[k] + q[3] * t[k] + ut[k])
}

pub fn compose(a: &[f64; 7], b: &[f64; 7]) -> [f64; 7] {
    let qa = [a[3], a[4], a[5], a[6]];
    let p = rotate(qa, [b[0], b[1], b[2]]);
    let q = qmul(qa, [b[3], b[4], b[5], b[6]]);
    [
        a[0] + p[0],
        a[1] + p[1],
        a[2] + p[2],
        q[0],
        q[1],
        q[2],
        q[3],
    ]
}

pub fn inverse(a: &[f64; 7]) -> [f64; 7] {
    let qc = [-a[3], -a[4], -a[5], a[6]];
    let p = rotate(qc, [a[0], a[1], a[2]]);
    [-p[0], -p[1], -p[2], qc[0], qc[1], qc[2], qc[3]]
}

// --- checks ------------------------------------------------------------------------

/// Smallest singular value of the 6×6 base Jacobian (cyclic Jacobi
/// eigenvalues of JᵀJ).
pub fn sigma_min<D: ArmDriver>(d: &D, q: &[f64; 6]) -> f64 {
    let Some(j) = d.jacobian(&pad(q)) else {
        return 0.0;
    };
    let mut a = [[0.0; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            a[r][c] = (0..6).map(|k| j[k][r] * j[k][c]).sum();
        }
    }
    for _ in 0..50 {
        let mut off = 0.0;
        for p in 0..6 {
            for q in p + 1..6 {
                off += a[p][q] * a[p][q];
                if a[p][q].abs() < 1e-15 {
                    continue;
                }
                let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
                let (s, c) = theta.sin_cos();
                for row in a.iter_mut() {
                    let (kp, kq) = (row[p], row[q]);
                    row[p] = c * kp - s * kq;
                    row[q] = s * kp + c * kq;
                }
                for k in 0..6 {
                    let (pk, qk) = (a[p][k], a[q][k]);
                    a[p][k] = c * pk - s * qk;
                    a[q][k] = s * pk + c * qk;
                }
            }
        }
        if off < 1e-24 {
            break;
        }
    }
    (0..6)
        .map(|k| a[k][k])
        .fold(f64::INFINITY, f64::min)
        .max(0.0)
        .sqrt()
}

/// One configuration: joint-limit margin and singularity distance.
pub fn check_q<D: ArmDriver>(d: &D, limits: &Limits, q: &[f64; 6]) -> Result<(), String> {
    for (k, &(lo, hi)) in limits.iter().enumerate() {
        if q[k] < lo + JOINT_MARGIN || q[k] > hi - JOINT_MARGIN {
            return Err(format!(
                "joint {} at {:.3} rad is within {JOINT_MARGIN} rad of its limit [{lo:.3}, {hi:.3}]",
                k + 1,
                q[k]
            ));
        }
    }
    if q[2].sin().abs() < SIN_MIN {
        return Err(format!(
            "elbow nearly straight (joint 3 at {:.1}°)",
            q[2] * 180.0 / PI
        ));
    }
    if q[4].sin().abs() < SIN_MIN {
        return Err(format!(
            "wrist singularity (joint 5 at {:.1}°)",
            q[4] * 180.0 / PI
        ));
    }
    let s = sigma_min(d, q);
    if s < SIGMA_MIN {
        return Err(format!(
            "near a singularity (σmin {s:.4} < {SIGMA_MIN}; wrist centre near the base axis?)"
        ));
    }
    Ok(())
}

fn samples(dur: f64) -> impl Iterator<Item = f64> {
    let n = (dur / STEP).ceil() as usize;
    (0..=n).map(move |i| (i as f64 * STEP).min(dur))
}

fn low(name: &str, t: f64, z: f64) -> Result<(), String> {
    if z < z_min() {
        return Err(format!(
            "{name} at t = {t:.2} s: TCP {z:.3} m above the base, below {:.3} m (UR_HW_MIN_Z)",
            z_min()
        ));
    }
    Ok(())
}

/// Joint path from the start state `q0` (measured TCP z `z0`).
pub fn check_joint<D: ArmDriver>(
    d: &D,
    limits: &Limits,
    q0: &[f64; 6],
    z0: f64,
    path: &JointPath,
) -> Result<(), String> {
    let fk_z = |q: &[f64; 6]| {
        d.forward_kinematics(&pad(q))
            .map(|p| p[2])
            .ok_or("no forward kinematics")
    };
    let base_z = fk_z(q0)?;
    for t in samples(path.dur) {
        let (q, _) = (path.f)(t);
        check_q(d, limits, &q).map_err(|e| format!("{} at t = {t:.2} s: {e}", path.name))?;
        low(path.name, t, fk_z(&q)? - base_z + z0)?;
    }
    Ok(())
}

/// Cartesian path from the start state (`q0`, measured TCP pose `p0`). The
/// host model may lack the controller's TCP: the measured start pose fixes
/// the offset.
pub fn check_cart<D: ArmDriver>(
    d: &D,
    limits: &Limits,
    q0: &[f64; 6],
    p0: &[f64; 7],
    path: &CartPath,
) -> Result<(), String> {
    let model0 = d
        .forward_kinematics(&pad(q0))
        .ok_or("no forward kinematics")?;
    let tool_inv = inverse(&compose(&inverse(&model0), p0));
    let mut prev = *q0;
    for t in samples(path.dur) {
        let (p, _) = (path.f)(t);
        let at = |e: String| format!("{} at t = {t:.2} s: {e}", path.name);
        low(path.name, t, p[2])?;
        let q = d
            .ik_one(&compose(&p, &tool_inv), &pad(&prev), IkKind::Near)
            .ok_or_else(|| at("no IK solution near the previous sample".into()))?;
        let q: [f64; 6] = core::array::from_fn(|k| q[k]);
        let jump = (0..6).map(|k| (q[k] - prev[k]).abs()).fold(0.0, f64::max);
        if jump > MAX_JUMP {
            return Err(at(format!("IK branch change ({jump:.2} rad in one step)")));
        }
        check_q(d, limits, &q).map_err(at)?;
        prev = q;
    }
    Ok(())
}
