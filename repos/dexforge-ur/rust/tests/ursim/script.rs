//! Every assembled program compiles on the controller. Each is uploaded as
//! [`script::compile_only`] (`halt` first), so the controller compiles it and
//! executes nothing, even while the arm is powered off. The controller
//! reports errors to the client that uploaded the program (primary
//! interface, 30001).

use super::*;
use dexforge_ur_core::ur::script::{self, ControllerError, SourceMap};

/// Compile errors arrive within a few tens of ms of the upload.
const WAIT: Duration = Duration::from_millis(1500);

/// `main`/`main_gripper`/`no_op` include every other module.
const PROGRAMS: [(&str, bool); 3] = [("no_op", false), ("main", false), ("main_gripper", true)];

/// "module:line (program line n, col c): reason\n    source text".
fn describe(program: &str, map: &SourceMap, e: &ControllerError) -> String {
    // Line 2 is the inserted `halt`.
    let line = (e.line - 1).max(1) as usize;
    let (module, src_line) = map.get(line - 1).copied().unwrap_or(("?", 0));
    let text = program.lines().nth(line - 1).unwrap_or("").trim();
    format!(
        "{module}.script:{src_line} (program line {line}, col {}): {}\n    {text}",
        e.column, e.reason
    )
}

fn compile(host: &str, program: &str, map: &SourceMap) -> Vec<String> {
    script::upload_and_collect(host, &script::compile_only(program), WAIT)
        .expect("controller primary interface (port 30001)")
        .iter()
        .map(|e| describe(program, map, e))
        .collect()
}

#[test]
fn every_program_compiles() {
    let _serial = serial();
    let host = host();
    let mut failures = Vec::new();
    for (main, gripper) in PROGRAMS {
        let (program, map) = script::assemble_mapped(main, &script::test_params(gripper)).unwrap();
        for e in compile(&host, &program, &map) {
            failures.push(format!("[{main}] {e}"));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A broken module is reported with its module, line and the controller's
/// reason, so `every_program_compiles` failures point at the source.
#[test]
fn errors_point_at_the_module_line() {
    let _serial = serial();
    let host = host();
    let (program, map) = script::assemble_mapped("main", &script::test_params(false)).unwrap();
    let lines: Vec<&str> = program.lines().collect();

    // An unknown name is reported at its own line.
    let at = map
        .iter()
        .position(|(m, _)| *m == "urcontrol")
        .and_then(|first| {
            (first..lines.len()).find(|&i| map[i].0 == "urcontrol" && lines[i].trim() == "sync()")
        })
        .expect("a `sync()` line in urcontrol");
    let indent = &lines[at][..lines[at].len() - lines[at].trim_start().len()];
    let mut broken: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    broken[at] = format!("{indent}dexforge_no_such_function()");
    let errors = compile(&host, &(broken.join("\n") + "\n"), &map);
    println!("{}", errors.join("\n"));
    let (module, src_line) = map[at];
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].starts_with(&format!("{module}.script:{src_line} ")),
        "{}",
        errors[0]
    );
    assert!(
        errors[0].contains("dexforge_no_such_function"),
        "{}",
        errors[0]
    );

    // A missing `end` is a syntax error (reported where the parser notices).
    let end = (0..lines.len())
        .find(|&i| map[i].0 == "urcontrol" && lines[i].trim() == "end")
        .expect("an `end` in urcontrol");
    let mut broken: Vec<&str> = lines.clone();
    broken.remove(end);
    let errors = compile(&host, &(broken.join("\n") + "\n"), &map);
    println!("{}", errors.join("\n"));
    assert!(!errors.is_empty(), "a missing `end` must be reported");
    assert!(errors[0].contains("syntax_error"), "{}", errors[0]);
}
