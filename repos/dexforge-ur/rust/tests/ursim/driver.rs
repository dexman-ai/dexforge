use super::*;

#[test]
fn ursim_end_to_end() {
    let _serial = serial();
    let host = host();
    let mut rig =
        connect(Ur5Driver::new(options(&host), dexhal_plugin::perf_counter).expect("manifest"));
    go_home(&mut rig, &WORK_Q);

    // --- contract, state, echo -------------------------------------------
    let v = rig.vendor("contract_version", &[]).unwrap();
    assert_eq!(
        i32::from_le_bytes(v[..4].try_into().unwrap()),
        CONTRACT_VERSION
    );
    let s0 = rig.state();
    assert!(s0.q[..6].iter().all(|v| v.is_finite()));
    assert!(s0.tcp_pose.iter().all(|v| v.is_finite()));
    assert!(s0.wrench.iter().all(|v| v.is_finite()));
    assert_eq!(s0.native_reflex_fired, 0.0);
    let t_a = s0.hw_timestamp;
    let h_a = s0.receive_time;
    let before = dexhal_plugin::perf_counter();
    let s = rig.idle(0.2);
    let after = dexhal_plugin::perf_counter();
    assert!(s.hw_timestamp > t_a, "controller timestamp advances");
    // host-side times are on the host's perf_counter clock
    assert!(
        s.receive_time > h_a && s.receive_time > before && s.receive_time <= after,
        "receive_time {} in ({before}, {after}]",
        s.receive_time
    );
    let echo = s.cmd_timestamp_echo;
    let round_trip = s.receive_time - echo;
    assert!(
        echo.is_finite() && (0.0..0.05).contains(&round_trip),
        "echo {echo}, round trip {round_trip}"
    );
    assert!(s.gripper_cmd_timestamp_echo.is_nan(), "no gripper");
    // a kernel-issued cmd_timestamp is forwarded and echoed unchanged
    let mut sent = Vec::new();
    let mut s = rig.state();
    for _ in 0..100 {
        let mut c = CoreCommand::IDLE;
        c.cmd_timestamp = dexhal_plugin::perf_counter() - 0.25;
        sent.push(c.cmd_timestamp);
        s = rig.cycle(&c);
    }
    assert!(
        sent.contains(&s.cmd_timestamp_echo),
        "echo {} is a forwarded cmd_timestamp",
        s.cmd_timestamp_echo
    );
    assert!((0.0..=1.0).contains(&s.speed_scaling));
    assert_eq!(s.wrench_valid, 1.0);
    let diag = rig.aux("diag_config");
    assert_eq!(diag[0] as i32, CONTRACT_VERSION);
    let ov = rig.aux("diag_override");
    assert_eq!(
        (ov[0] as i32, s.override_code),
        (cmd_type::STOP, 0.0),
        "idle: stop, no override"
    );
    println!(
        "connected; q {:?}; round trip {:.2} ms",
        &s0.q[..6],
        round_trip * 1e3
    );

    // --- config at standstill: tare, tcp, payload ------------------------
    rig.vendor("tare", &[]).expect("tare at standstill");
    rig.d
        .set_tcp_offset_native(&[0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
        .expect("tcp at standstill");
    rig.d
        .set_payload_native(&Payload {
            mass: 0.5,
            com: [0.0, 0.0, 0.02],
            inertia: [[0.0; 3]; 3],
        })
        .expect("payload");
    let s = rig.idle(0.1);
    let dz = s.tcp_pose[2] - s0.tcp_pose[2];
    println!("tcp offset moved the reported TCP by {dz:+.4} m (z)");
    assert!(
        (s.tcp_pose[..3]
            .iter()
            .zip(&s0.tcp_pose[..3])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            - 0.05)
            .abs()
            < 1e-3
    );
    assert_eq!(s.wrench_valid, 0.0, "a payload change invalidates the tare");
    rig.vendor("tare", &[]).expect("re-tare");
    let s = rig.idle(0.1);
    assert_eq!(s.wrench_valid, 1.0, "valid again after the tare");

    // --- JointVel ---------------------------------------------------------
    let q0 = rig.state().q;
    let s = rig.run(1.0, |_, _| joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, 0.3]));
    let moved = s.q[5] - q0[5];
    println!(
        "joint_vel 0.3 rad/s for 1 s: wrist 3 moved {moved:.3} rad, qd {:.3}",
        s.qd[5]
    );
    assert!(moved > 0.2 && moved < 0.32, "moved {moved}");
    assert!((s.qd[5] - 0.3).abs() < 0.02);

    // a config block that needs standstill is refused while moving
    let refused = rig
        .d
        .set_tcp_offset_native(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(refused.is_err(), "block 1 must be refused while moving");
    assert!(
        rig.vendor("tare", &[]).is_err(),
        "tare must be refused while moving"
    );
    let s = rig.idle(0.5);
    assert!(max_abs(&s.qd[..6]) < 1e-3, "idle stops the arm");
    rig.d
        .set_tcp_offset_native(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        .expect("tcp after stop");
    let s = rig.idle(0.1);
    assert_eq!(
        s.fault_code, 0.0,
        "a refusal is cleared by the next accepted block"
    );

    // --- JointPos: smooth return to q0 -------------------------------------
    let start = s.q;
    let s = rig.run(1.5, |t, _| {
        let a = (t / 1.2).min(1.0);
        let w = 0.5 - 0.5 * (std::f64::consts::PI * a).cos();
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::JointPos.code();
        for k in 0..6 {
            c.target_q[k] = start[k] + (q0[k] - start[k]) * w;
        }
        c
    });
    let err = max_abs(&core::array::from_fn::<f64, 6, _>(|k| s.q[k] - q0[k]));
    println!("joint_pos back to q0: max error {err:.5} rad");
    assert!(err < 2e-3, "joint_pos error {err}");

    // --- CartesianPose: 3 cm down and back ---------------------------------
    let p0 = rig.idle(0.2).tcp_pose;
    let path = |t: f64| {
        let a = (t / 1.0).min(1.0);
        -0.03 * (0.5 - 0.5 * (std::f64::consts::PI * a).cos())
    };
    let s = rig.run(1.3, |t, _| {
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::CartesianPose.code();
        c.target_pose = p0;
        c.target_pose[2] += path(t);
        c
    });
    let dz = s.tcp_pose[2] - p0[2];
    println!(
        "cartesian_pose -3 cm: dz {dz:+.4} m, dx {:+.5}",
        s.tcp_pose[0] - p0[0]
    );
    assert!((dz + 0.03).abs() < 2e-3, "dz {dz}");
    assert!((s.tcp_pose[0] - p0[0]).abs() < 2e-3);

    // --- CartesianTwist: back up at 3 cm/s ---------------------------------
    let z1 = s.tcp_pose[2];
    let s = rig.run(1.0, |_, _| {
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::CartesianTwist.code();
        c.target_twist = [0.0, 0.0, 0.03, 0.0, 0.0, 0.0];
        c
    });
    let s_stop = rig.idle(0.4);
    let dz = s_stop.tcp_pose[2] - z1;
    println!(
        "cartesian_twist +3 cm/s for 1 s: dz {dz:+.4} m (vz at end {:+.4})",
        s.tcp_twist[2]
    );
    assert!(dz > 0.02 && dz < 0.035, "dz {dz}");

    // --- watchdog: the command stream stops ---------------------------------
    rig.run(0.3, |_, _| joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, -0.2]));
    std::thread::sleep(Duration::from_millis(700));
    let s = rig.state();
    println!(
        "watchdog: qd {:.4}, override {} {:?}",
        s.qd[5],
        s.override_code,
        rig.aux("diag_override")
    );
    assert!(s.qd[5].abs() < 1e-3, "watchdog stops the arm");
    assert_eq!(s.override_code, 3.0, "override type watchdog");
    let s = rig.idle(0.2);
    assert_eq!(s.override_code, 0.0, "a fresh command clears the watchdog");
    assert_eq!(s.fault_code, 0.0);

    // --- commanded reflex: injected 20 N against a 10 N threshold ----------
    rig.vendor("test_wrench", &f64s(&[0.0, 0.0, 20.0, 0.0, 0.0, 0.0]))
        .expect("inject");
    let mut fired_at = None;
    let guarded = || {
        let mut c = joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, 0.1]);
        c.reflex_threshold = [10.0, 10.0, 10.0, f64::NAN, f64::NAN, f64::NAN];
        c.reflex_action_code = 0.0;
        c
    };
    let s = rig.run(1.0, |t, s| {
        if fired_at.is_none() && s.native_reflex_fired != 0.0 {
            fired_at = Some(t);
        }
        guarded()
    });
    println!(
        "reflex: fired {} after {:?} s, qd {:.4}, override {:?}",
        s.native_reflex_fired,
        fired_at,
        s.qd[5],
        rig.aux("diag_override")
    );
    assert_eq!(s.native_reflex_fired, 1.0);
    assert!(fired_at.unwrap() < 0.2);
    assert!(s.qd[5].abs() < 1e-3, "reflex stop");
    // latched while the guarded command continues; Idle (or disarming the
    // reflex) acknowledges it
    rig.vendor("test_wrench", &f64s(&[0.0; 6]))
        .expect("clear injection");
    let s = rig.run(0.2, |_, _| guarded());
    assert_eq!(s.native_reflex_fired, 1.0, "latched until acknowledged");
    assert!(s.qd[5].abs() < 1e-3, "still stopped");
    rig.idle(0.1);
    let s = rig.idle(0.05);
    assert_eq!(s.native_reflex_fired, 0.0, "Idle acknowledges the reflex");

    // --- safety threshold: latches even without a commanded reflex --------
    rig.vendor("test_wrench", &f64s(&[0.0, 0.0, 80.0, 0.0, 0.0, 0.0]))
        .expect("inject");
    let s = rig.run(0.3, |_, _| joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, 0.1]));
    println!("safety: fired {} qd {:.4}", s.native_reflex_fired, s.qd[5]);
    assert_eq!(s.native_reflex_fired, 1.0);
    assert_eq!(s.override_code, 2.0, "a safety reflex, not a commanded one");
    rig.vendor("test_wrench", &f64s(&[0.0; 6]))
        .expect("clear injection");
    rig.idle(0.2);
    assert_eq!(rig.idle(0.05).native_reflex_fired, 0.0);

    // --- yield reflex: the arm moves along the injected force ----------------
    let p = rig.idle(0.1).tcp_pose;
    rig.vendor("test_wrench", &f64s(&[0.0, 0.0, 15.0, 0.0, 0.0, 0.0]))
        .expect("inject");
    let s = rig.run(0.3, |_, _| {
        let mut c = joint_vel([0.0; 6]);
        c.reflex_threshold = [10.0, 10.0, 10.0, f64::NAN, f64::NAN, f64::NAN];
        c.reflex_action_code = 1.0;
        c
    });
    rig.vendor("test_wrench", &f64s(&[0.0; 6]))
        .expect("clear injection");
    let dz = s.tcp_pose[2] - p[2];
    println!("yield: fired {} dz {dz:+.4} m", s.native_reflex_fired);
    assert_eq!(s.native_reflex_fired, 1.0);
    assert!(dz > 0.002, "yield follows +z force");
    let s = rig.idle(0.5);
    assert_eq!(s.native_reflex_fired, 0.0);
    assert!(max_abs(&s.qd[..6]) < 1e-3);

    // --- CartesianWrench: K = 0 admittance on (wrench + F_virt) -------------
    rig.vendor("tare", &[])
        .expect("tare before the wrench test");
    let wrench_mode = |f_virt_z: f64| {
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::CartesianWrench.code();
        c.target_wrench = [0.0, 0.0, f_virt_z, 0.0, 0.0, 0.0];
        c.task_mass_m = [5.0, 5.0, 5.0, 0.5, 0.5, 0.5];
        c.task_damping_b = [200.0, 200.0, 200.0, 10.0, 10.0, 10.0];
        c
    };
    rig.vendor("test_wrench", &f64s(&[0.0, 0.0, 10.0, 0.0, 0.0, 0.0]))
        .expect("inject");
    let p = rig.idle(0.1).tcp_pose;
    let s = rig.run(0.6, |_, _| wrench_mode(0.0));
    let dz = s.tcp_pose[2] - p[2];
    println!(
        "wrench mode, 10 N: dz {dz:+.4} m, vz {:+.4} m/s (expect ~0.05)",
        s.tcp_twist[2]
    );
    assert!(
        (s.tcp_twist[2] - 0.05).abs() < 0.01,
        "admittance velocity F/D"
    );
    assert!(dz > 0.015);
    let p = rig.idle(0.4).tcp_pose;
    let s = rig.run(0.5, |_, _| wrench_mode(-10.0));
    let d = (0..3)
        .map(|k| (s.tcp_pose[k] - p[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    println!("wrench mode, 10 N with -10 N F_virt: moved {d:.5} m");
    assert!(d < 1e-3, "an opposite F_virt cancels the measured wrench");

    // a commanded twist adds to the hand-guided motion (ramped, no jump)
    rig.idle(0.4);
    // (net -10 N: down, away from the top of the workspace the +z tests reached)
    let mut vx_max_step: f64 = 0.0;
    let mut last_vx = f64::NAN;
    let s = rig.run(0.6, |_, s| {
        if last_vx.is_finite() {
            vx_max_step = vx_max_step.max((s.tcp_twist[0] - last_vx).abs());
        }
        last_vx = s.tcp_twist[0];
        let mut c = wrench_mode(-20.0);
        c.target_twist = [0.04, 0.0, 0.0, 0.0, 0.0, 0.0];
        c
    });
    println!(
        "wrench mode, -10 N + 4 cm/s x: v ({:+.4}, {:+.4}) m/s (expect 0.04, -0.05), max dvx {:.4}/tick",
        s.tcp_twist[0], s.tcp_twist[2], vx_max_step
    );
    assert!((s.tcp_twist[0] - 0.04).abs() < 0.01, "feedforward");
    assert!((s.tcp_twist[2] + 0.05).abs() < 0.01, "admittance adds");
    assert!(vx_max_step < 0.01, "ramped feedforward, step {vx_max_step}");

    // the native deadband is taken off the measured wrench, not F_virt
    rig.idle(0.4);
    rig.d
        .set_wrench_deadband_native(&[4.0, 4.0, 4.0, 0.5, 0.5, 0.5])
        .expect("deadband");
    let s = rig.run(0.6, |_, _| wrench_mode(0.0));
    println!(
        "wrench mode, 10 N, 4 N deadband: vz {:+.4} m/s (expect ~0.03)",
        s.tcp_twist[2]
    );
    assert!((s.tcp_twist[2] - 0.03).abs() < 0.01, "deadband");
    let p = rig.idle(0.4).tcp_pose;
    let s = rig.run(0.5, |_, _| wrench_mode(-6.0));
    let d = dist3(&s.tcp_pose, &p);
    println!("wrench mode, 10 N, 4 N deadband, -6 N F_virt: moved {d:.5} m");
    assert!(d < 1e-3, "F_virt is not deadbanded");
    rig.idle(0.4);
    rig.d
        .set_wrench_deadband_native(&[0.0; 6])
        .expect("clear deadband");
    rig.vendor("test_wrench", &f64s(&[0.0; 6]))
        .expect("clear injection");
    rig.idle(0.4);

    // --- runtime limits block ------------------------------------------------
    let mut limits = [3.0; 16];
    limits[5] = 0.1; // wrist 3 speed
    rig.vendor("limits", &f64s(&limits)).expect("limits");
    let s = rig.run(0.6, |_, _| joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, 0.3]));
    println!("limits: wrist 3 qd {:.4} (cap 0.1)", s.qd[5]);
    assert!(s.qd[5] < 0.105, "limit applies");
    rig.idle(0.4);
    rig.vendor(
        "limits",
        &f64s(&[
            3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 1.0, 5.0, 3.0, 15.0,
        ]),
    )
    .expect("limits");

    // --- return to the start pose, disconnect / reconnect ---------------------
    let start = rig.idle(0.1).q;
    let home = s0.q;
    let s = rig.run(3.0, |t, _| {
        let a = (t / 2.5).min(1.0);
        let w = 0.5 - 0.5 * (std::f64::consts::PI * a).cos();
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::JointPos.code();
        for k in 0..6 {
            c.target_q[k] = start[k] + (home[k] - start[k]) * w;
        }
        c
    });
    assert!(
        max_abs(&core::array::from_fn::<f64, 6, _>(|k| s.q[k] - home[k])) < 2e-3,
        "back home"
    );
    rig.idle(0.3);
    rig.d.disconnect().expect("disconnect");
    let s = rig.state();
    assert!(s.q[0].is_nan(), "disconnected state is unknown");
    rig.d.connect().expect("reconnect");
    let s = rig.idle(0.3);
    assert_eq!(s.fault_code, 0.0);
    rig.d.disconnect().expect("disconnect");
}

#[test]
fn ursim_other_model_connects() {
    // The same implementation serves every model; the controller arm type
    // does not matter for the link itself.
    let _serial = serial();
    let host = host();
    let mut rig =
        connect(Ur3eDriver::new(options(&host), dexhal_plugin::perf_counter).expect("manifest"));
    let s = rig.idle(0.2);
    assert!(s.q[..6].iter().all(|v| v.is_finite()));
    rig.d.disconnect().expect("disconnect");
}

/// Well-conditioned start pose (elbow bent, tool down) for the compliance and
/// waypoint tests, away from the elbow singularity a stretched arm sits in.
const WORK_Q: [f64; 6] = [-1.6007, -1.6229, -0.9037, -2.2116, 1.5951, -0.2458];

/// URSim's boot pose: arm straight up, elbow and wrist singular.
const BOOT_Q: [f64; 6] = [
    0.0,
    -std::f64::consts::FRAC_PI_2,
    0.0,
    -std::f64::consts::FRAC_PI_2,
    0.0,
    0.0,
];

/// Rotation vector of q1 q0^-1 (quaternions x, y, z, w): the base-frame
/// rotation from q0 to q1.
fn rel_rotvec(q0: &[f64], q1: &[f64]) -> [f64; 3] {
    let (x0, y0, z0, w0) = (-q0[0], -q0[1], -q0[2], q0[3]);
    let (x1, y1, z1, w1) = (q1[0], q1[1], q1[2], q1[3]);
    let w = w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0;
    let v = [
        w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
        w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0,
        w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0,
    ];
    let (w, v) = if w < 0.0 { (-w, v.map(|c| -c)) } else { (w, v) };
    let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if s < 1e-12 {
        return [0.0; 3];
    }
    let angle = 2.0 * s.atan2(w);
    v.map(|c| c / s * angle)
}

/// Cartesian velocities go through the controller IK: at a singular pose an
/// unreachable twist holds the arm and reports override type 4 instead of
/// ending the program (speedl raised `inv_kin_convergence` there).
#[test]
fn ursim_cartesian_ik() {
    let _serial = serial();
    let host = host();
    let mut rig =
        connect(Ur5Driver::new(options(&host), dexhal_plugin::perf_counter).expect("manifest"));

    go_home(&mut rig, &BOOT_Q);
    let q0 = rig.state().q;
    let s = rig.run(0.3, |_, _| twist([0.0, 0.0, 0.03, 0.0, 0.0, 0.0]));
    let ov = rig.aux("diag_override");
    println!(
        "singular +z twist: override {} {ov:?}, fault {}, max qd {:.4}",
        s.override_code,
        s.fault_code,
        max_abs(&s.qd[..6])
    );
    assert_eq!(s.fault_code, 0.0, "program still running");
    assert_eq!(s.override_code, 4.0, "override type unreachable");
    assert!(ov[1] > 50.0, "held for the whole stream");
    assert!(max_abs(&core::array::from_fn::<f64, 6, _>(|k| s.q[k] - q0[k])) < 1e-3);
    let s = rig.idle(0.1);
    assert_eq!(s.override_code, 0.0, "not latched");
    assert_eq!(s.fault_code, 0.0);

    // rotation about the TCP, in base axes (speedl's convention)
    go_home(&mut rig, &WORK_Q);
    let p0 = rig.state().tcp_pose;
    rig.run(1.0, |_, _| twist([0.0, 0.0, 0.0, 0.0, 0.0, 0.2]));
    let s = rig.idle(0.4);
    let r = rel_rotvec(&p0[3..7], &s.tcp_pose[3..7]);
    let dp = max_abs(&[0, 1, 2].map(|k| s.tcp_pose[k] - p0[k]));
    println!("twist wz 0.2 rad/s for 1 s: rotation {r:+.4?}, position change {dp:.5} m");
    assert!((r[2] - 0.2).abs() < 0.02, "rotation about base z: {r:?}");
    assert!(r[0].abs() < 0.005 && r[1].abs() < 0.005);
    assert!(dp < 2e-3, "TCP stays in place");
    assert_eq!(s.override_code, 0.0);
    assert_eq!(s.fault_code, 0.0);
}

/// Recovery from controller-side IK failures.
/// - Guarded: a Cartesian pose target out of reach (the arm stretched straight
///   up, the target above it) holds the arm with override type 4 and no
///   fault; the next reachable command moves the arm, no `clear_faults`.
/// - Unguarded: an IK runtime exception ends the controller program (here a
///   program whose `get_inverse_kin` fails replaces the driver's). The driver
///   reports a link fault, and `clear_faults` restarts the script.
#[test]
fn ursim_ik_failure_recovery() {
    use dexforge_ur_core::ur::driver::fault;
    use dexforge_ur_core::ur::script;

    let _serial = serial();
    let host = host();
    let mut rig =
        connect(Ur5Driver::new(options(&host), dexhal_plugin::perf_counter).expect("manifest"));

    go_home(&mut rig, &BOOT_Q);
    let s0 = rig.state();
    let mut above = s0.tcp_pose;
    above[2] += 0.05;
    let s = rig.run(0.5, |_, _| cart_pose(above));
    println!(
        "pose 5 cm beyond reach: override {}, fault {}",
        s.override_code, s.fault_code
    );
    assert_eq!(s.fault_code, fault::OK, "program still running");
    assert_eq!(s.override_code, 4.0, "override type unreachable");
    assert!(max_abs(&core::array::from_fn::<f64, 6, _>(|k| s.q[k] - s0.q[k])) < 1e-3);

    go_home(&mut rig, &WORK_Q);
    let p0 = rig.state().tcp_pose;
    let mut below = p0;
    below[2] -= 0.02;
    let s = rig.run(1.5, |_, _| cart_pose(below));
    println!("reachable pose after: dz {:+.4} m", s.tcp_pose[2] - p0[2]);
    assert_eq!(s.override_code, 0.0);
    assert_eq!(s.fault_code, fault::OK);
    assert!(
        (s.tcp_pose[2] - below[2]).abs() < 2e-3,
        "moved to the target"
    );

    // unguarded: the exception ends the program
    let errors = script::upload_and_collect(
        &host,
        "def dexforge_ik_failure():\n  q = get_inverse_kin(p[3.0, 0.0, 0.5, 0.0, 3.1416, 0.0])\nend\n",
        Duration::from_millis(1500),
    )
    .expect("primary interface (30001)");
    println!("controller: {errors:?}");
    assert!(
        errors.iter().any(|e| e.reason.starts_with("inv_kin")),
        "get_inverse_kin must raise: {errors:?}"
    );
    let t0 = Instant::now();
    let mut s = rig.state();
    while s.fault_code == fault::OK && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(PERIOD);
        s = rig.state();
    }
    assert_eq!(s.fault_code, fault::LINK, "program ended: link fault");

    rig.d
        .clear_faults()
        .expect("clear_faults restarts the script");
    let s = rig.idle(0.3);
    assert_eq!(s.fault_code, fault::OK, "recovered");
    let q0 = s.q;
    rig.run(0.5, |_, _| joint_vel([0.0, 0.0, 0.0, 0.0, 0.0, 0.2]));
    let s = rig.idle(0.3);
    assert!(
        (s.q[5] - q0[5] - 0.1).abs() < 0.02,
        "control after recovery"
    );
    assert_eq!(s.fault_code, fault::OK);
    go_home(&mut rig, &WORK_Q);
    rig.d.disconnect().unwrap();
}

#[test]
fn ursim_admittance() {
    let _serial = serial();
    let host = host();
    let mut rig =
        connect(Ur5Driver::new(options(&host), dexhal_plugin::perf_counter).expect("manifest"));
    assert!(rig
        .d
        .manifest()
        .supports_mode(ActiveMode::CartesianAdmittance));
    go_home(&mut rig, &WORK_Q);
    let home = rig.idle(0.2).q;
    rig.vendor("tare", &[]).expect("tare");
    let p0 = rig.idle(0.1).tcp_pose;
    let inject = |rig: &mut Rig<_>, w: [f64; 6]| {
        rig.vendor("test_wrench", &f64s(&w)).expect("inject");
    };

    // --- no force: holds the target -------------------------------------------
    let s = rig.run(0.5, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    let drift = dist3(&s.tcp_pose, &p0);
    println!("admittance hold: drift {drift:.5} m");
    assert!(drift < 1e-3, "drift {drift}");
    assert_eq!(rig.aux("diag_override")[0] as i32, cmd_type::ADMITTANCE);

    // --- 10 N along +z: F/K = 1 cm ----------------------------------------------
    inject(&mut rig, [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]);
    let s = rig.run(1.2, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    let dz = s.tcp_pose[2] - p0[2];
    println!(
        "admittance 10 N, K 1000: dz {dz:+.4} m (expect +0.0100), dx {:+.5}, diag_link {:?}",
        s.tcp_pose[0] - p0[0],
        rig.aux("diag_link")
    );
    assert!((dz - 0.01).abs() < 1.5e-3, "dz {dz}");
    assert!((s.tcp_pose[0] - p0[0]).abs() < 1e-3 && (s.tcp_pose[1] - p0[1]).abs() < 1e-3);
    assert!(angle_between(&s.tcp_pose, &p0) < 5e-3, "no rotation");

    // --- an opposite F_virt cancels it --------------------------------------------
    let s = rig.run(1.2, |_, _| {
        admittance(p0, gains(1000.0), NAN7, [0.0, 0.0, -10.0, 0.0, 0.0, 0.0])
    });
    let d = dist3(&s.tcp_pose, &p0);
    println!("admittance 10 N with -10 N F_virt: offset {d:.5} m");
    assert!(d < 1.5e-3, "offset {d}");

    // --- 10 N with a 4 N native deadband: (10 - 4)/K = 6 mm -----------------------
    rig.d
        .set_wrench_deadband_native(&[4.0, 4.0, 4.0, 0.5, 0.5, 0.5])
        .expect("deadband");
    let s = rig.run(1.2, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    let dz = s.tcp_pose[2] - p0[2];
    println!("admittance 10 N, 4 N deadband: dz {dz:+.4} m (expect +0.0060)");
    assert!((dz - 0.006).abs() < 1.5e-3, "dz {dz}");
    rig.d
        .set_wrench_deadband_native(&[0.0; 6])
        .expect("clear deadband");
    assert!(rig
        .d
        .set_wrench_deadband_native(&[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .is_err());

    // --- stiffness change mid-stream (config cycle): 2 cm, no jump -----------------
    rig.run(1.0, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    let mut last_z = f64::NAN;
    let mut max_step: f64 = 0.0;
    let s = rig.run(1.5, |_, s| {
        if last_z.is_finite() {
            max_step = max_step.max((s.tcp_pose[2] - last_z).abs());
        }
        last_z = s.tcp_pose[2];
        admittance(p0, gains(500.0), NAN7, [0.0; 6])
    });
    let dz = s.tcp_pose[2] - p0[2];
    println!(
        "admittance K 1000 -> 500: dz {dz:+.4} m (expect +0.0200), max step {:.2} mm/tick",
        max_step * 1e3
    );
    assert!((dz - 0.02).abs() < 2e-3, "dz {dz}");
    assert!(max_step < 2e-4, "smooth transition, step {max_step}");
    assert_eq!(s.fault_code, 0.0);

    // --- task frame rotated 90° about y, only task x compliant ---------------------
    // task x = base -z: base Fz deflects along base z, base Fx meets rigid axes
    let (s45, c45) = (
        std::f64::consts::FRAC_PI_4.sin(),
        std::f64::consts::FRAC_PI_4.cos(),
    );
    let frame = [0.0, 0.0, 0.0, 0.0, s45, 0.0, c45];
    let x_only = Gains {
        m: [10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        d: [200.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        k: [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    };
    inject(&mut rig, [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let s = rig.run(1.5, |_, _| admittance(p0, x_only, frame, [0.0; 6]));
    let d = dist3(&s.tcp_pose, &p0);
    println!("task frame: base Fx on rigid axes moved {d:.5} m");
    assert!(d < 1.5e-3, "rigid axes, moved {d}");
    inject(&mut rig, [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]);
    let s = rig.run(1.2, |_, _| admittance(p0, x_only, frame, [0.0; 6]));
    let dz = s.tcp_pose[2] - p0[2];
    println!("task frame: base Fz along task -x: dz {dz:+.4} m (expect +0.0100)");
    assert!((dz - 0.01).abs() < 1.5e-3, "dz {dz}");

    // --- trace a line in x at 2 cm/s while keeping the contact offset ---------------
    let s = rig.run(1.0, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    assert!((s.tcp_pose[2] - p0[2] - 0.01).abs() < 1.5e-3);
    let mut worst: f64 = 0.0;
    let s = rig.run(1.5, |t, s| {
        let mut target = p0;
        target[0] += 0.02 * t.min(1.0);
        if t > 0.2 {
            worst = worst.max((s.tcp_pose[2] - p0[2] - 0.01).abs());
        }
        let mut c = admittance(target, gains(1000.0), NAN7, [0.0; 6]);
        c.target_twist = [if t < 1.0 { 0.02 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0, 0.0];
        c
    });
    let dx = s.tcp_pose[0] - p0[0];
    println!(
        "line trace: dx {dx:+.4} m (expect +0.0200), worst z offset error {:.2} mm",
        worst * 1e3
    );
    assert!((dx - 0.02).abs() < 1.5e-3, "dx {dx}");
    assert!(worst < 1.5e-3, "contact offset kept, worst {worst}");

    // --- release: back to the target, then home ------------------------------------
    inject(&mut rig, [0.0; 6]);
    let s = rig.run(1.2, |_, _| admittance(p0, gains(1000.0), NAN7, [0.0; 6]));
    assert!(dist3(&s.tcp_pose, &p0) < 1.5e-3, "returns to the target");
    go_home(&mut rig, &home);
    rig.d.disconnect().expect("disconnect");
}

#[test]
fn ursim_waypoints() {
    let _serial = serial();
    let host = host();
    let mut o = options(&host);
    o.control_freq_hz = Some(100);
    let d = Ur5Driver::new(o, dexhal_plugin::perf_counter).expect("manifest");
    assert!(d.waypoint_mode());
    let mut rig = connect(d);
    rig.every = 5; // 100 Hz commands, 500 Hz state
    go_home(&mut rig, &WORK_Q);
    let home = rig.idle(0.2).q;

    // --- joint ramp with feedforward: smooth between waypoints --------------------
    let q0 = home;
    // per controller cycle: the host can read a frame twice or miss one, so
    // normalise by the controller timestamp step
    let mut dqd: Vec<f64> = Vec::new();
    let (mut last_qd, mut last_ts) = (f64::NAN, f64::NAN);
    let s = rig.run(2.0, |t, s| {
        if s.hw_timestamp != last_ts {
            let cycles = ((s.hw_timestamp - last_ts) / 0.002).round();
            if t > 0.05 && t < 1.5 && cycles >= 1.0 {
                dqd.push((s.qd[5] - last_qd).abs() / cycles);
            }
            (last_qd, last_ts) = (s.qd[5], s.hw_timestamp);
        }
        let (w, dw) = ramp(t, 1.5);
        let mut q = q0;
        q[5] += 0.3 * w;
        joint_pos(&q, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.3 * dw])
    });
    let err = s.q[5] - (q0[5] + 0.3);
    let max_dqd = dqd.iter().fold(0.0_f64, |a, &b| a.max(b));
    let rough = dqd.iter().filter(|&&x| x > 4e-3).count() as f64 / dqd.len() as f64;
    println!(
        "waypoints joint ramp 0.3 rad: final error {err:+.5} rad, qd change per cycle: max {max_dqd:.4}, {:.1}% above 4e-3, diag_link {:?}, late ticks {}, late writes {}",
        100.0 * rough,
        rig.aux("diag_link"),
        rig.late,
        rig.late_writes
    );
    assert!(err.abs() < 2e-3, "final error {err}");
    // the profile's peak acceleration is 0.66 rad/s² (1.3e-3 per cycle); steps
    // at the 10 ms waypoints would put ~20% of cycles at ~0.006+. URSim runs
    // ~4% slow and drops a real-time cycle every ~50 ms; the catch-up after
    // each slip shows as an isolated cycle around 4e-3
    assert!(
        rough < 0.02,
        "smooth: {:.1}% of cycles above 4e-3",
        100.0 * rough
    );
    assert!(max_dqd < 0.01, "smooth, max change {max_dqd}");
    assert_eq!(rig.aux("diag_override")[0] as i32, cmd_type::SERVO_J);

    // --- Cartesian: -2 cm z and 0.15 rad about base z -------------------------------
    let p0 = rig.idle(0.2).tcp_pose;
    let s = rig.run(1.4, |t, _| {
        let (w, dw) = ramp(t, 1.0);
        let mut target = rotated_z(&p0, 0.15 * w);
        target[2] = p0[2] - 0.02 * w;
        let mut c = CoreCommand::IDLE;
        c.control_mode = ActiveMode::CartesianPose.code();
        c.target_pose = target;
        c.target_twist = [0.0, 0.0, -0.02 * dw, 0.0, 0.0, 0.15 * dw];
        c
    });
    let mut goal = rotated_z(&p0, 0.15);
    goal[2] -= 0.02;
    let (pe, re) = (dist3(&s.tcp_pose, &goal), angle_between(&s.tcp_pose, &goal));
    println!("waypoints cartesian: position error {pe:.5} m, rotation error {re:.5} rad");
    assert!(pe < 2e-3, "position error {pe}");
    assert!(re < 5e-3, "rotation error {re}");

    // --- admittance in waypoint mode, stiffness change mid-stream --------------------
    rig.idle(0.3); // tare needs standstill
    rig.vendor("tare", &[]).expect("tare");
    let p1 = rig.idle(0.2).tcp_pose;
    rig.vendor("test_wrench", &f64s(&[0.0, 0.0, 10.0, 0.0, 0.0, 0.0]))
        .expect("inject");
    let s = rig.run(1.2, |_, _| admittance(p1, gains(1000.0), NAN7, [0.0; 6]));
    let dz = s.tcp_pose[2] - p1[2];
    println!("waypoints admittance 10 N, K 1000: dz {dz:+.4} m");
    assert!((dz - 0.01).abs() < 1.5e-3, "dz {dz}");
    let s = rig.run(1.5, |_, _| admittance(p1, gains(500.0), NAN7, [0.0; 6]));
    let dz = s.tcp_pose[2] - p1[2];
    println!("waypoints admittance K 500: dz {dz:+.4} m");
    assert!((dz - 0.02).abs() < 2e-3, "dz {dz}");
    rig.vendor("test_wrench", &f64s(&[0.0; 6]))
        .expect("clear injection");
    let s = rig.run(1.2, |_, _| admittance(p1, gains(1000.0), NAN7, [0.0; 6]));
    assert!(dist3(&s.tcp_pose, &p1) < 1.5e-3, "returns to the target");
    assert_eq!(s.fault_code, 0.0);

    go_home(&mut rig, &home);
    rig.d.disconnect().expect("disconnect");
}
