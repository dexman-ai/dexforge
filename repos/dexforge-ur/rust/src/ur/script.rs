//! Assembly and upload of the URScript programs (WI-26).
//!
//! The scripts are embedded at build time. A program is assembled the way
//! dexware does it: wrapped in one `def`, with `from x import *` lines
//! inlined (each module once), `global` lines dropped and the `#ur:` prefix
//! of `#ur:end` removed. The load-time constants are generated from
//! [`super::registers::SCRIPT_CONSTANTS`] and the variant's static
//! configuration, and placed at the top of the program.

use std::fmt::Write as _;
use std::io::Write as _;
use std::net::TcpStream;
use std::string::String;
use std::time::Duration;

use super::registers::{self, SCRIPT_CONSTANTS};
use super::vendor::UrConfig;

/// Embedded script sources by module name.
pub const MODULES: &[(&str, &str)] = &[
    ("main", include_str!("script/main.script")),
    ("main_gripper", include_str!("script/main_gripper.script")),
    ("no_op", include_str!("script/no_op.script")),
    ("urcommon", include_str!("script/urcommon.script")),
    ("urcontrol", include_str!("script/urcontrol.script")),
    ("rqcontrol", include_str!("script/rqcontrol.script")),
    ("rqlib", include_str!("script/rqlib.script")),
];

/// Static (load-time) parameters of the program. Everything that can change
/// at runtime goes through config blocks or the fixed ints instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptParams {
    /// Control period (s): `1 / ur.controller_freq_hz`.
    pub time_slice: f64,
    /// Waypoint period (s), `1 / control_freq_hz` when the kernel runs below
    /// the controller rate; 0 for a dense reference (D1).
    pub waypoint_period: f64,
    /// Default watchdog limit (cycles), used while input int 27 is ≤ 0.
    pub watchdog_cycles: i32,
    pub has_gripper: bool,
    pub vendor: UrConfig,
    /// Default backstop clamps until the first limits block (rad/s, rad/s²).
    pub joint_speed: [f64; 6],
    pub joint_accel: [f64; 6],
    /// Linear speed, linear accel, rotational speed, rotational accel.
    pub cartesian: [f64; 4],
}

fn float(v: f64) -> String {
    let mut s = std::format!("{v:.9}");
    while s.ends_with('0') && !s.ends_with(".0") {
        s.pop();
    }
    s
}

fn list(v: &[f64]) -> String {
    let items: std::vec::Vec<String> = v.iter().map(|x| float(*x)).collect();
    std::format!("[{}]", items.join(", "))
}

/// The constant header (one `NAME = value` per line).
pub fn constants(p: &ScriptParams) -> String {
    let mut out = String::new();
    for (name, value) in SCRIPT_CONSTANTS {
        let _ = writeln!(out, "{name} = {value}");
    }
    let v = &p.vendor;
    let b = |x: bool| if x { "True" } else { "False" };
    let floats: [(&str, f64); 12] = [
        ("TIME_SLICE", p.time_slice),
        ("WAYPOINT_PERIOD", p.waypoint_period),
        ("STANDSTILL_EPS", v.standstill_eps),
        ("SERVO_GAIN", v.servo_gain),
        ("SERVO_FILTER_TAU", v.servo_filter_tau),
        ("DEFAULT_FILTER_TAU", v.native_filter_tau),
        ("DEFAULT_CONTACT_FORCE", v.contact_force),
        ("DEFAULT_CONTACT_TORQUE", v.contact_torque),
        ("DEFAULT_SAFETY_FORCE", v.safety_force),
        ("DEFAULT_SAFETY_TORQUE", v.safety_torque),
        ("DEFAULT_LINEAR_SPEED", p.cartesian[0]),
        ("DEFAULT_LINEAR_ACCEL", p.cartesian[1]),
    ];
    for (name, value) in floats {
        let _ = writeln!(out, "{name} = {}", float(value));
    }
    let _ = writeln!(out, "DEFAULT_ROTATIONAL_SPEED = {}", float(p.cartesian[2]));
    let _ = writeln!(out, "DEFAULT_ROTATIONAL_ACCEL = {}", float(p.cartesian[3]));
    let lists: [(&str, &[f64]); 6] = [
        ("DEFAULT_JOINT_SPEED", &p.joint_speed),
        ("DEFAULT_JOINT_ACCEL", &p.joint_accel),
        ("DEFAULT_ADMITTANCE_MASS", &v.admittance_mass),
        ("DEFAULT_ADMITTANCE_DAMPING", &v.admittance_damping),
        ("YIELD_MASS", &v.yield_mass),
        ("YIELD_DAMPING", &v.yield_damping),
    ];
    for (name, value) in lists {
        let _ = writeln!(out, "{name} = {}", list(value));
    }
    let _ = writeln!(out, "DEFAULT_WATCHDOG_CYCLES = {}", p.watchdog_cycles);
    let _ = writeln!(out, "TEST_INJECTION = {}", b(v.test_injection));
    let _ = writeln!(out, "HAS_GRIPPER = {}", b(p.has_gripper));
    let _ = writeln!(out, "GRIPPER_OPEN_COUNTS = {}", v.gripper_open_counts);
    let _ = writeln!(out, "GRIPPER_CLOSED_COUNTS = {}", v.gripper_closed_counts);
    out
}

/// Where an assembled program line came from: `(module, 1-based line)`; the
/// constant header is module `"constants"`, the wrapper lines `"program"`.
pub type SourceMap = std::vec::Vec<(&'static str, usize)>;

fn inline(
    name: &str,
    out: &mut String,
    seen: &mut std::vec::Vec<&'static str>,
    map: &mut SourceMap,
) -> Result<(), String> {
    let (key, src) = MODULES
        .iter()
        .find(|(n, _)| *n == name)
        .ok_or_else(|| std::format!("unknown script module `{name}`"))?;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("from ") {
            let dep = rest.split_whitespace().next().unwrap_or("");
            let dep = dep.rsplit('.').next().unwrap_or(dep);
            let (key, _) = MODULES
                .iter()
                .find(|(n, _)| *n == dep)
                .ok_or_else(|| std::format!("unknown script module `{dep}`"))?;
            if !seen.contains(key) {
                seen.push(key);
                inline(dep, out, seen, map)?;
            }
        } else if t.starts_with("global") {
        } else {
            out.push_str("  ");
            out.push_str(&line.replacen("#ur:", "", 1));
            out.push('\n');
            map.push((key, i + 1));
        }
    }
    Ok(())
}

/// Assemble the program `main_module` (`main`, `main_gripper` or `no_op`)
/// with the constant header.
pub fn assemble(main_module: &str, params: &ScriptParams) -> Result<String, String> {
    assemble_mapped(main_module, params).map(|(program, _)| program)
}

/// [`assemble`], plus the source of every program line (index = line − 1).
pub fn assemble_mapped(
    main_module: &str,
    params: &ScriptParams,
) -> Result<(String, SourceMap), String> {
    let mut out = String::from("def dexforge_ur():\n");
    let mut map = std::vec![("program", 1)];
    for (i, line) in constants(params).lines().enumerate() {
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
        map.push(("constants", i + 1));
    }
    let mut seen = std::vec![];
    inline(main_module, &mut out, &mut seen, &mut map)?;
    out.push_str("end\n");
    map.push(("program", map.len() + 1));
    Ok((out, map))
}

/// An error the controller reported for an uploaded program.
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerError {
    /// 1-based line and column in the uploaded program.
    pub line: i32,
    pub column: i32,
    /// The controller's text, e.g. `syntax_error_on_line:6:end:`.
    pub reason: String,
}

/// `program` (one `def … end`) with `halt` as its first statement: the
/// controller compiles all of it but executes nothing (an unpowered arm
/// doesn't start it at all). Program line `n > 1` becomes line `n + 1`.
///
/// Nesting the program in another `def` instead would make its top-level
/// assignments locals, invisible to its functions.
pub fn compile_only(program: &str) -> String {
    let mut lines = program.lines();
    let mut out = std::string::String::new();
    if let Some(def) = lines.next() {
        out.push_str(def);
        out.push('\n');
    }
    let rest: std::vec::Vec<&str> = lines.collect();
    let indent = rest
        .iter()
        .find(|l| !l.trim().is_empty())
        .map_or("  ", |l| &l[..l.len() - l.trim_start().len()]);
    out.push_str(indent);
    out.push_str("halt\n");
    for line in rest {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Send `program` to the primary interface (30001) and collect the runtime
/// exceptions (compile errors included) the controller reports within `wait`.
/// The controller reports them only to the client that sent the program.
pub fn upload_and_collect(
    host: &str,
    program: &str,
    wait: Duration,
) -> std::io::Result<std::vec::Vec<ControllerError>> {
    use std::io::Read as _;
    use std::time::Instant;
    let addr = super::resolve(host, 30001)?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    s.set_read_timeout(Some(Duration::from_millis(50)))?;
    s.write_all(program.as_bytes())?;
    let deadline = Instant::now() + wait;
    let mut buf = std::vec::Vec::new();
    let mut chunk = [0u8; 65536];
    let mut errors = std::vec::Vec::new();
    while Instant::now() < deadline {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) => return Err(e),
        }
        // Primary packets: i32 length (incl. header), u8 type. Robot
        // messages (type 20): u64 time, i8 source, u8 message type; type 10
        // is a runtime exception: i32 line, i32 column, text.
        while buf.len() >= 5 {
            let len = i32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            if len < 5 {
                return Err(std::io::Error::other("bad primary-interface packet"));
            }
            if buf.len() < len {
                break;
            }
            let body = &buf[5..len];
            if buf[4] == 20 && body.len() >= 18 && body[9] == 10 {
                let r = &body[10..];
                errors.push(ControllerError {
                    line: i32::from_be_bytes([r[0], r[1], r[2], r[3]]),
                    column: i32::from_be_bytes([r[4], r[5], r[6], r[7]]),
                    reason: String::from_utf8_lossy(&r[8..]).into_owned(),
                });
            }
            buf.drain(..len);
        }
    }
    Ok(errors)
}

/// The program for a variant.
pub fn program(params: &ScriptParams) -> Result<String, String> {
    assemble(
        if params.has_gripper {
            "main_gripper"
        } else {
            "main"
        },
        params,
    )
}

/// Send a program to the secondary/real-time script port (30003).
pub fn upload(host: &str, port: u16, program: &str, timeout: Duration) -> std::io::Result<()> {
    let addr = super::resolve(host, port)?;
    let mut s = TcpStream::connect_timeout(&addr, timeout)?;
    s.set_write_timeout(Some(timeout))?;
    s.write_all(program.as_bytes())?;
    s.flush()
}

/// Default parameters, for tests.
pub fn test_params(has_gripper: bool) -> ScriptParams {
    ScriptParams {
        time_slice: 0.002,
        waypoint_period: 0.0,
        watchdog_cycles: 250,
        has_gripper,
        vendor: UrConfig::DEFAULT,
        joint_speed: [3.0; 6],
        joint_accel: [15.0; 6],
        cartesian: [1.0, 5.0, 3.0, 15.0],
    }
}

/// Every `NAME` the scripts read as a constant that the header must define.
pub fn referenced_constants(src: &str) -> std::vec::Vec<&str> {
    let mut out = std::vec::Vec::new();
    for word in src.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let is_const = word.len() > 2
            && word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && word
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            && word.contains('_');
        if is_const && !out.contains(&word) {
            out.push(word);
        }
    }
    out
}

const _: () = assert!(registers::CONTRACT_VERSION == 3);

#[cfg(test)]
mod tests {
    use super::*;

    fn defined(header: &str) -> std::vec::Vec<&str> {
        header
            .lines()
            .filter_map(|l| l.split(" = ").next())
            .collect()
    }

    #[test]
    fn programs_assemble_with_balanced_blocks() {
        for gripper in [false, true] {
            let prog = program(&test_params(gripper)).unwrap();
            assert!(prog.starts_with("def dexforge_ur():\n"));
            assert!(prog.ends_with("end\n"));
            assert!(!prog.contains("#ur:"));
            assert!(!prog.contains("\n  from "));
            assert_eq!(prog.contains("rq_thread_fn"), gripper);
            assert_eq!(prog.matches("def urcontrol_unused").count(), 0);
            assert_eq!(prog.matches("def ur_start():").count(), 1);
            // the injected period is the only definition (no 2 ms override)
            assert_eq!(prog.matches("\n  TIME_SLICE =").count(), 1);
        }
        let no_op = assemble("no_op", &test_params(false)).unwrap();
        assert!(no_op.contains("write_output_integer_register(OUT_CMD_TIMESTAMP_ECHO, -1)"));
    }

    #[test]
    fn source_map_points_at_the_module_line() {
        for main in ["no_op", "main", "main_gripper"] {
            let (prog, map) = assemble_mapped(main, &test_params(true)).unwrap();
            let lines: std::vec::Vec<&str> = prog.lines().collect();
            assert_eq!(lines.len(), map.len(), "{main}");
            for (text, (module, line)) in lines.iter().zip(&map) {
                if let Some(src) = MODULES.iter().find(|(n, _)| n == module).map(|(_, s)| *s) {
                    let orig = src.lines().nth(line - 1).unwrap();
                    assert_eq!(text.trim_start(), orig.replacen("#ur:", "", 1).trim_start());
                }
            }
        }
        let wrapped = compile_only("def p():\n  x = 1\nend\n");
        assert_eq!(wrapped, "def p():\n  halt\n  x = 1\nend\n");
    }

    #[test]
    fn every_script_constant_is_defined() {
        let header = constants(&test_params(true));
        let names = defined(&header);
        // Constants defined by the scripts themselves.
        let local = [
            "GRIPPER_SOCKET",
            "JOINT_TOLERANCE",
            "IK_BRANCH_RATIO",
            "IK_POSITION_TOL",
            "IK_ROTATION_TOL",
            "SPEEDL_HORIZON",
        ];
        for (module, src) in MODULES {
            if *module == "rqlib" {
                continue;
            }
            for c in referenced_constants(src) {
                assert!(
                    names.contains(&c) || local.contains(&c),
                    "{module}: constant {c} is not injected"
                );
            }
        }
    }

    #[test]
    fn header_values_match_the_register_table() {
        let header = constants(&test_params(false));
        assert!(header.contains("IN_CMD_TYPE = 25\n"));
        assert!(header.contains("IN_REFLEX_THRESHOLD = 42\n"));
        assert!(header.contains("OUT_CONTRACT_VERSION = 31\n"));
        assert!(header.contains("TIME_SLICE = 0.002\n"));
        assert!(header.contains("WAYPOINT_PERIOD = 0.0\n"));
        assert!(header.contains("DEFAULT_JOINT_SPEED = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]\n"));
        assert!(header.contains("TEST_INJECTION = False\n"));
        assert_eq!(float(1e-6), "0.000001");
        assert_eq!(float(250.0), "250.0");
    }
}
