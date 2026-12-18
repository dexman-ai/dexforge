//! One test per motion mode and shape. Each starts from the current pose,
//! preflights the path, runs it, holds the end for [`SETTLE`], and checks the
//! recording.

use super::common::*;
use super::plan::{self, CartPath, JointPath};
use super::record::{track, validate_cart, validate_joint, Tol, SETTLE};
use super::Session;
use dexhal::math::{ActiveMode, ArmDriver, CoreCommand};

/// Joint amplitude of the waves (rad).
const WAVE: f64 = 0.15;
/// Radius of the joint-space circles (rad).
const JOINT_R: f64 = 0.15;
/// Side of the squares and radius of the circles (m).
const SIDE: f64 = 0.04;
const RADIUS: f64 = 0.03;

const JOINT: Tol = Tol {
    max: 5e-3,
    closure: 2e-3,
    rot: f64::INFINITY,
    vel_rms: 0.02,
    lag: 0.03,
};
const CART: Tol = Tol {
    max: 3e-3,
    closure: 1.5e-3,
    rot: 0.01,
    vel_rms: 0.01,
    lag: 0.03,
};

/// Horizontal unit vectors at the start TCP: radial (away from the base
/// axis) and tangential.
fn horizontal(p0: &[f64; 7]) -> ([f64; 3], [f64; 3]) {
    let n = p0[0].hypot(p0[1]).max(1e-6);
    let r = [p0[0] / n, p0[1] / n, 0.0];
    (r, [-r[1], r[0], 0.0])
}

fn joint_run(
    s: &mut Session,
    name: &str,
    path: &JointPath,
    tol: Tol,
    cmd: impl Fn(&[f64; 6], &[f64; 6]) -> CoreCommand,
) {
    let q0 = s.q0();
    plan::check_joint(&s.rig.d, &s.limits, &q0, s.start.tcp_pose[2], path)
        .unwrap_or_else(|e| panic!("{name} refused: {e}"));
    let rows = track(&mut s.rig, path.dur + SETTLE, |t| {
        let (q, qd) = (path.f)(t);
        cmd(&q, &qd)
    });
    let end = rows.last().unwrap().s;
    s.rig.idle(0.2);
    validate_joint(name, &rows, &end, path, tol);
}

fn cart_run(
    s: &mut Session,
    name: &str,
    path: &CartPath,
    tol: Tol,
    cmd: impl Fn(&[f64; 7], &[f64; 6]) -> CoreCommand,
) {
    let (q0, p0) = (s.q0(), s.start.tcp_pose);
    plan::check_cart(&s.rig.d, &s.limits, &q0, &p0, path)
        .unwrap_or_else(|e| panic!("{name} refused: {e}"));
    let rows = track(&mut s.rig, path.dur + SETTLE, |t| {
        let (p, tw) = (path.f)(t);
        cmd(&p, &tw)
    });
    let end = rows.last().unwrap().s;
    s.rig.idle(0.2);
    validate_cart(name, &rows, &end, path, tol);
}

/// The circle in the plane of joints 2 and 3 through q0, centred on the side
/// that clears the preflight: one side can run into the shoulder
/// singularity.
fn joint_circle<D: ArmDriver>(d: &D, limits: &plan::Limits, q0: [f64; 6], z0: f64) -> JointPath {
    let clear = |p: &JointPath| plan::check_joint(d, limits, &q0, z0, p).is_ok();
    let [a, b] = [JOINT_R, -JOINT_R].map(|r| plan::joint_circle(q0, 1, 2, r, 6.0));
    if clear(&a) || !clear(&b) {
        a
    } else {
        b
    }
}

fn shapes(p0: [f64; 7]) -> [CartPath; 3] {
    let (r, t) = horizontal(&p0);
    let neg = |v: [f64; 3]| v.map(|x| -x);
    [
        // inwards first: towards the base, away from the reach limit
        plan::square(p0, neg(r), t, SIDE, 6.0),
        plan::circle(p0, r, t, RADIUS, 6.0),
        // centre above p0: the TCP only rises
        CartPath {
            name: "vertical_circle",
            ..plan::circle(p0, [0.0, 0.0, -1.0], t, RADIUS, 6.0)
        },
    ]
}

// --- preflight (no arm) ------------------------------------------------------------

#[test]
fn preflight_rejects_singular_and_limit_poses() {
    use dexforge_ur_core::ur::UrOptions;
    let d = super::driver("ur5", UrOptions::new("127.0.0.1"));
    let lim = super::limits("ur5");
    let work = [-1.6007, -1.6229, -0.9037, -2.2116, 1.5951, -0.2458];
    plan::check_q(&d, &lim, &work).expect("bent-elbow, tool-down pose");
    println!("σmin at the work pose: {:.4}", plan::sigma_min(&d, &work));
    let half_pi = std::f64::consts::FRAC_PI_2;
    let reject = |q: [f64; 6], why: &str| {
        let e = plan::check_q(&d, &lim, &q).expect_err(why);
        println!("{why}: {e}");
    };
    reject(
        [0.0, -half_pi, 0.0, -half_pi, 0.0, 0.0],
        "boot pose (straight up)",
    );
    let mut q = work;
    q[2] = 0.05;
    reject(q, "straight elbow");
    let mut q = work;
    q[4] = 0.1;
    reject(q, "wrist 2 at zero");
    let mut q = work;
    q[2] = 3.0;
    reject(q, "elbow at its limit");
    let mut q = work;
    q[0] = 6.1;
    reject(q, "base at its limit");
    // wrist centre over the base axis
    reject(
        [0.0, -2.835, 2.2845, -1.8, half_pi, 0.0],
        "shoulder singularity",
    );

    // paths from the work pose pass, a long one into the table does not
    let p0 = d.forward_kinematics(&plan::pad(&work)).unwrap();
    for path in shapes(p0) {
        plan::check_cart(&d, &lim, &work, &p0, &path).expect(path.name);
    }
    let dive = plan::square(p0, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], p0[2], 6.0);
    plan::check_cart(&d, &lim, &work, &p0, &dive).expect_err("below the table");
    plan::check_joint(
        &d,
        &lim,
        &work,
        p0[2],
        &plan::joint_wave(work, [WAVE; 6], 4.0),
    )
    .expect("joint wave");

    // UR3e pose whose default circle (shoulder back) nears the shoulder
    // singularity: the mirrored one is taken
    let d = super::driver("ur3e", UrOptions::new("127.0.0.1"));
    let lim = super::limits("ur3e");
    let q0 = [2.3620, -1.9914, 1.4200, -1.7827, -1.6777, 3.2489];
    let z0 = d.forward_kinematics(&plan::pad(&q0)).unwrap()[2];
    let shoulder_back = plan::joint_circle(q0, 1, 2, JOINT_R, 6.0);
    plan::check_joint(&d, &lim, &q0, z0, &shoulder_back).expect_err("shoulder singularity");
    let circle = joint_circle(&d, &lim, q0, z0);
    plan::check_joint(&d, &lim, &q0, z0, &circle).expect("mirrored circle");
}

// --- joint modes -------------------------------------------------------------------

#[test]
fn hw_joint_pos() {
    let mut s = Session::open(None);
    let q0 = s.q0();
    let pos = |q: &[f64; 6], qd: &[f64; 6]| joint_pos(q, qd);
    joint_run(
        &mut s,
        "joint_pos_wave",
        &plan::joint_wave(q0, [WAVE; 6], 4.0),
        JOINT,
        pos,
    );
    let circle = joint_circle(&s.rig.d, &s.limits, q0, s.start.tcp_pose[2]);
    joint_run(&mut s, "joint_pos_circle", &circle, JOINT, pos);
}

#[test]
fn hw_joint_vel() {
    let mut s = Session::open(None);
    let q0 = s.q0();
    // velocity only: position follows by integration, so looser bounds
    let tol = Tol {
        max: 2e-2,
        closure: 5e-3,
        ..JOINT
    };
    let vel = |_: &[f64; 6], qd: &[f64; 6]| joint_vel(*qd);
    joint_run(
        &mut s,
        "joint_vel_wave",
        &plan::joint_wave(q0, [WAVE; 6], 4.0),
        tol,
        vel,
    );
    let circle = joint_circle(&s.rig.d, &s.limits, q0, s.start.tcp_pose[2]);
    joint_run(&mut s, "joint_vel_circle", &circle, tol, vel);
}

// --- Cartesian modes -------------------------------------------------------------

/// Pose with its twist as feedforward, as the kernel sends it (D5).
fn pose_ff(p: &[f64; 7], tw: &[f64; 6]) -> CoreCommand {
    CoreCommand {
        target_twist: *tw,
        ..cart_pose(*p)
    }
}

#[test]
fn hw_cartesian_pose() {
    let mut s = Session::open(None);
    let p0 = s.start.tcp_pose;
    for path in shapes(p0) {
        cart_run(&mut s, &format!("pose_{}", path.name), &path, CART, pose_ff);
    }
    let rot = plan::rotation_z(p0, 0.3, 5.0);
    cart_run(&mut s, "pose_rotation", &rot, CART, pose_ff);
}

#[test]
fn hw_cartesian_twist() {
    let mut s = Session::open(None);
    let p0 = s.start.tcp_pose;
    // feedforward only: position error is integrated velocity error
    let tol = Tol {
        max: 5e-3,
        closure: 3e-3,
        ..CART
    };
    let [sq, ci, _] = shapes(p0);
    for path in [sq, ci] {
        cart_run(
            &mut s,
            &format!("twist_{}", path.name),
            &path,
            tol,
            |_, tw| twist(*tw),
        );
    }
}

#[test]
fn hw_cartesian_admittance() {
    let mut s = Session::open(None);
    s.rig.vendor("tare", &[]).expect("tare at standstill");
    let start = s.rig.idle(0.2);
    s.start = start;
    // stiff spring to the moving target; free air, so it tracks it
    let tol = Tol {
        max: 4e-3,
        closure: 2e-3,
        ..CART
    };
    let [sq, ci, _] = shapes(start.tcp_pose);
    for path in [sq, ci] {
        cart_run(
            &mut s,
            &format!("admittance_{}", path.name),
            &path,
            tol,
            |p, tw| CoreCommand {
                target_twist: *tw,
                ..admittance(*p, gains(2000.0), NAN7, [0.0; 6])
            },
        );
    }
}

#[test]
fn hw_cartesian_wrench_hold() {
    let mut s = Session::open(None);
    s.rig.vendor("tare", &[]).expect("tare at standstill");
    let p0 = s.rig.idle(0.2).tcp_pose;
    let mut c = CoreCommand::IDLE;
    c.control_mode = ActiveMode::CartesianWrench.code();
    c.target_wrench = [0.0; 6];
    c.task_mass_m = [5.0, 5.0, 5.0, 0.5, 0.5, 0.5];
    c.task_damping_b = [1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0];
    let rows = track(&mut s.rig, 3.0, |_| c);
    let end = s.rig.idle(0.2);
    let drift = rows
        .iter()
        .map(|r| dist3(&r.s.tcp_pose, &p0))
        .fold(0.0, f64::max);
    let csv = super::record::save("wrench_hold", &rows);
    println!(
        "wrench_hold: drift {:.2} mm\n  {}",
        drift * 1e3,
        csv.display()
    );
    for r in &rows {
        assert_eq!(r.s.fault_code, 0.0, "fault at t = {:.3} s", r.t);
    }
    assert_eq!(end.fault_code, 0.0);
    assert!(drift < 0.015, "zero-wrench drift {:.1} mm", drift * 1e3);
}

// --- waypoint mode (kernel at 100 Hz) --------------------------------------------

#[test]
fn hw_waypoints_100hz() {
    let mut s = Session::open(Some(100));
    let q0 = s.q0();
    let jtol = Tol { max: 8e-3, ..JOINT };
    let wave = plan::joint_wave(q0, [WAVE; 6], 4.0);
    joint_run(&mut s, "waypoint_joint_wave", &wave, jtol, |q, qd| {
        joint_pos(q, qd)
    });
    s.start = s.rig.idle(0.2);
    let p0 = s.start.tcp_pose;
    let ctol = Tol { max: 5e-3, ..CART };
    let [_, ci, _] = shapes(p0);
    // the twist is each waypoint's end velocity: without it every segment
    // stops at its waypoint (a ripple at the waypoint rate)
    cart_run(&mut s, "waypoint_pose_circle", &ci, ctol, |p, tw| {
        CoreCommand {
            target_twist: *tw,
            ..cart_pose(*p)
        }
    });
}
