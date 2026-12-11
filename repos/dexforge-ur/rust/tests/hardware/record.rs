//! Run a reference path, record command and state every tick (one per
//! controller cycle, [`Rig`]), save it as CSV and validate it from
//! proprioception.

use std::io::Write as _;
use std::path::PathBuf;

use super::common::*;
use super::plan::{CartPath, JointPath};
use dexhal::math::{ArmDriver, CoreCommand, CoreState};

/// Time after the path ends to settle before the closure check (s).
pub const SETTLE: f64 = 0.6;
/// Latencies tried when aligning measurement and reference (s).
const MAX_LAG: f64 = 0.1;

pub struct Row {
    /// Controller time since the start ([`Rig::t`]).
    pub t: f64,
    pub cmd: CoreCommand,
    pub s: CoreState,
    /// `diag_link` with the state: stale controller cycles (no fresh
    /// command), dropped RTDE samples, cycle overruns.
    pub link: [f64; 3],
    /// Transport events of the cycle that wrote `cmd` ([`Rig::events`]).
    pub events: Vec<[f64; 5]>,
}

/// Stream `f(t)` for `secs` and record every tick (the state is the one
/// read just before the command was sent). Paced as [`Rig::run`].
pub fn track<D: ArmDriver>(
    rig: &mut Rig<D>,
    secs: f64,
    mut f: impl FnMut(f64) -> CoreCommand,
) -> Vec<Row> {
    let mut rows = Vec::with_capacity((secs * 520.0) as usize);
    let link = |rig: &Rig<D>| -> [f64; 3] {
        let v = rig.aux("diag_link");
        core::array::from_fn(|k| v[k])
    };
    let mut s = rig.start();
    rig.log = true;
    rig.events.clear();
    loop {
        let t = rig.t(&s);
        if t >= secs {
            break;
        }
        let cmd = f(t);
        rows.push(Row {
            t,
            cmd,
            s,
            link: link(rig),
            events: Vec::new(),
        });
        s = rig.cycle(&cmd);
        rows.last_mut().unwrap().events = core::mem::take(&mut rig.events);
    }
    rig.log = false;
    rows
}

/// Controller cycles the loop skipped (no tick on that cycle's sample) and
/// ticks that saw a sample it had already ticked on: both zero when the loop
/// paces on the controller.
fn missed_cycles(rows: &[Row]) -> (usize, usize) {
    let (mut skipped, mut repeated) = (0, 0);
    for w in rows.windows(2) {
        let steps = ((w[1].s.hw_timestamp - w[0].s.hw_timestamp) / 0.002).round();
        if steps < 1.0 {
            repeated += 1;
        } else {
            skipped += steps as usize - 1;
        }
    }
    (skipped, repeated)
}

/// Fails when more than 1 % of the controller cycles were skipped or any was
/// ticked twice.
fn paced(name: &str, rows: &[Row]) -> (usize, usize) {
    let (skipped, repeated) = missed_cycles(rows);
    assert_eq!(repeated, 0, "{name}: {repeated} ticks on a repeated sample");
    assert!(
        skipped * 100 <= rows.len(),
        "{name}: {skipped} of {} controller cycles skipped",
        rows.len() + skipped
    );
    (skipped, repeated)
}

/// Ticks whose state showed the controller running without a fresh command.
fn stale_ticks(rows: &[Row]) -> usize {
    rows.iter().filter(|r| r.link[0] > 0.0).count()
}

fn csv_dir() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ur_hardware");
    std::fs::create_dir_all(&dir).expect("create the CSV directory");
    dir
}

/// `t`, status, measured q / qd / TCP pose / twist / wrench, commanded
/// mode / q / qd / pose / twist; the transport events go to
/// `<name>_events.csv` (`tick`, then [`Rig::events`]).
pub fn save(name: &str, rows: &[Row]) -> PathBuf {
    let path = csv_dir().join(format!("{name}_events.csv"));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    writeln!(f, "tick,kind,a,b,c,d").unwrap();
    for (i, r) in rows.iter().enumerate() {
        for e in &r.events {
            writeln!(f, "{i},{},{},{},{},{}", e[0], e[1], e[2], e[3], e[4]).unwrap();
        }
    }
    drop(f);

    let path = csv_dir().join(format!("{name}.csv"));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut head: Vec<String> = [
        "t",
        "receive_time",
        "hw_timestamp",
        "fault",
        "override",
        "speed_scaling",
    ]
    .map(String::from)
    .to_vec();
    for (pre, n) in [
        ("q", 6),
        ("qd", 6),
        ("tcp", 7),
        ("twist", 6),
        ("wrench", 6),
        ("cmd_q", 6),
        ("cmd_qd", 6),
        ("cmd_pose", 7),
        ("cmd_twist", 6),
    ] {
        head.extend((0..n).map(|k| format!("{pre}{k}")));
    }
    head.push("cmd_mode".into());
    head.extend(["stale", "dropped", "overruns"].map(String::from));
    writeln!(f, "{}", head.join(",")).unwrap();
    for r in rows {
        let (s, c) = (&r.s, &r.cmd);
        let mut v = vec![
            r.t,
            s.receive_time,
            s.hw_timestamp,
            s.fault_code,
            s.override_code,
            s.speed_scaling,
        ];
        v.extend(&s.q[..6]);
        v.extend(&s.qd[..6]);
        v.extend(&s.tcp_pose);
        v.extend(&s.tcp_twist);
        v.extend(&s.wrench);
        v.extend(&c.target_q[..6]);
        v.extend(&c.target_qd[..6]);
        v.extend(&c.target_pose);
        v.extend(&c.target_twist);
        v.push(c.control_mode);
        v.extend(&r.link);
        let line: Vec<String> = v.iter().map(|x| x.to_string()).collect();
        writeln!(f, "{}", line.join(",")).unwrap();
    }
    path
}

/// Error bounds of one trajectory (m or rad).
#[derive(Clone, Copy)]
pub struct Tol {
    /// Largest deviation from the latency-aligned reference.
    pub max: f64,
    /// Distance from the start after settling: the paths are closed.
    pub closure: f64,
    /// Largest orientation deviation (rad), Cartesian paths.
    pub rot: f64,
    /// RMS velocity error (m/s or rad/s).
    pub vel_rms: f64,
    /// Largest fitted latency (s): with feedforward the servo tracks within
    /// a few cycles; pure position feedback lags by 1 / servo_gain.
    pub lag: f64,
}

struct Fit {
    lag: f64,
    max: f64,
    rms: f64,
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x * x, n + 1));
    (s / n.max(1) as f64).sqrt()
}

/// The latency (0..MAX_LAG, 2 ms steps) that best aligns the measurement
/// with the reference, and the errors at that latency.
fn fit(rows: &[Row], err: impl Fn(&Row, f64) -> f64) -> Fit {
    let mut best = Fit {
        lag: 0.0,
        max: f64::INFINITY,
        rms: f64::INFINITY,
    };
    for i in 0..=(MAX_LAG / 0.002).round() as usize {
        let lag = i as f64 * 0.002;
        let e: Vec<f64> = rows.iter().map(|r| err(r, (r.t - lag).max(0.0))).collect();
        let r = rms(e.iter().copied());
        if r < best.rms {
            best = Fit {
                lag,
                rms: r,
                max: e.iter().fold(0.0, |a, &b| a.max(b)),
            };
        }
    }
    best
}

fn healthy(name: &str, rows: &[Row]) {
    for r in rows {
        assert_eq!(r.s.fault_code, 0.0, "{name}: fault at t = {:.3} s", r.t);
        assert_eq!(
            r.s.override_code, 0.0,
            "{name}: override at t = {:.3} s (4 = unreachable)",
            r.t
        );
    }
}

/// Joint path: aligned position error, velocity error, closure on `end`.
pub fn validate_joint(name: &str, rows: &[Row], end: &CoreState, path: &JointPath, tol: Tol) {
    let csv = save(name, rows);
    healthy(name, rows);
    let q0 = (path.f)(0.0).0;
    let pos = fit(rows, |r, t| {
        let (q, _) = (path.f)(t);
        max_abs(&core::array::from_fn::<f64, 6, _>(|k| r.s.q[k] - q[k]))
    });
    let vel = rms(rows.iter().map(|r| {
        let (_, qd) = (path.f)((r.t - pos.lag).max(0.0));
        max_abs(&core::array::from_fn::<f64, 6, _>(|k| r.s.qd[k] - qd[k]))
    }));
    let closure = max_abs(&core::array::from_fn::<f64, 6, _>(|k| end.q[k] - q0[k]));
    println!(
        "{name}: lag {:.0} ms, error max {:.5} rms {:.5} rad, velocity rms {vel:.4} rad/s, \
         closure {closure:.5} rad, stale ticks {}, skipped cycles {}\n  {}",
        pos.lag * 1e3,
        pos.max,
        pos.rms,
        stale_ticks(rows),
        missed_cycles(rows).0,
        csv.display()
    );
    assert_eq!(end.fault_code, 0.0, "{name}: fault after settling");
    paced(name, rows);
    assert!(pos.lag < tol.lag, "{name}: lag {:.0} ms", pos.lag * 1e3);
    assert!(pos.max < tol.max, "{name}: max error {:.5} rad", pos.max);
    assert!(closure < tol.closure, "{name}: closure {closure:.5} rad");
    assert!(vel < tol.vel_rms, "{name}: velocity rms {vel:.4} rad/s");
}

/// Cartesian path: aligned position and orientation error, linear velocity
/// error, closure on `end`.
pub fn validate_cart(name: &str, rows: &[Row], end: &CoreState, path: &CartPath, tol: Tol) {
    let csv = save(name, rows);
    healthy(name, rows);
    let p0 = (path.f)(0.0).0;
    // latency from position and orientation together (0.1 m per rad), so a
    // pure rotation aligns too; the reported errors are each at that latency
    let fit = fit(rows, |r, t| {
        let p = (path.f)(t).0;
        dist3(&r.s.tcp_pose, &p) + 0.1 * angle_between(&r.s.tcp_pose, &p)
    });
    let at = |r: &Row| (path.f)((r.t - fit.lag).max(0.0));
    let e: Vec<f64> = rows
        .iter()
        .map(|r| dist3(&r.s.tcp_pose, &at(r).0))
        .collect();
    let pos = Fit {
        lag: fit.lag,
        max: e.iter().fold(0.0, |a, &b| a.max(b)),
        rms: rms(e.iter().copied()),
    };
    let rot = rows
        .iter()
        .map(|r| angle_between(&r.s.tcp_pose, &at(r).0))
        .fold(0.0, f64::max);
    let vel = rms(rows.iter().map(|r| {
        let tw = at(r).1;
        (0..3)
            .map(|k| (r.s.tcp_twist[k] - tw[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    }));
    let closure = dist3(&end.tcp_pose, &p0);
    println!(
        "{name}: lag {:.0} ms, error max {:.2} rms {:.2} mm, rotation max {rot:.4} rad, \
         velocity rms {:.1} mm/s, closure {:.2} mm, stale ticks {}, skipped cycles {}\n  {}",
        pos.lag * 1e3,
        pos.max * 1e3,
        pos.rms * 1e3,
        vel * 1e3,
        closure * 1e3,
        stale_ticks(rows),
        missed_cycles(rows).0,
        csv.display()
    );
    assert_eq!(end.fault_code, 0.0, "{name}: fault after settling");
    paced(name, rows);
    assert!(pos.lag < tol.lag, "{name}: lag {:.0} ms", pos.lag * 1e3);
    assert!(
        pos.max < tol.max,
        "{name}: max error {:.2} mm",
        pos.max * 1e3
    );
    assert!(rot < tol.rot, "{name}: rotation error {rot:.4} rad");
    assert!(
        closure < tol.closure,
        "{name}: closure {:.2} mm",
        closure * 1e3
    );
    assert!(
        vel < tol.vel_rms,
        "{name}: velocity rms {:.1} mm/s",
        vel * 1e3
    );
}
