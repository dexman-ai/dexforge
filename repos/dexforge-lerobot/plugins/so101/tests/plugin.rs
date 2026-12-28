//! Load the built `cdylib` as an application would. Never opens a serial port.

use dexhal::math::{fault_code, ArmDriver, ArmMath, CoreCommand, CoreState};
use dexhal_plugin::Plugin;
use std::path::{Path, PathBuf};

/// The newest copy of `file` cargo built for this profile. Where it lies depends on cargo's layout: beside the test or
/// in `deps/` (the old layout), or in this package's unit folders under `build/` (the newer build-dir layout).
fn find_cdylib(file: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent()?.to_path_buf();
    let profile = exe.ancestors().find(|d| d.parent() == Some(target.as_path())).unwrap_or(exe.parent()?);
    let mut found: Vec<PathBuf> = exe.ancestors().flat_map(|d| [d.join(file), d.join("deps").join(file)]).collect();
    let units = profile.join("build").join(env!("CARGO_PKG_NAME"));
    for unit in std::fs::read_dir(units).into_iter().flatten().flatten() {
        found.push(unit.path().join("out").join(file));
        found.push(unit.path().join(file));
    }
    found
        .into_iter()
        .filter(|p| p.is_file())
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
}

#[test]
fn loads_through_the_plugin_abi() {
    let file = format!(
        "{}dexforge_lerobot_so101{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let path = find_cdylib(&file).expect("cargo builds the cdylib with its tests");
    // SAFETY: the workspace's own plugin.
    let plugin = unsafe { Plugin::load(&path) }.expect("plugin loads");

    assert!(plugin.create_driver(b"bogus").is_err());
    assert!(plugin.create_math(b"bogus").is_err());
    let config = b"port=/dev/does-not-exist;max_step_deg=5";
    assert_eq!(plugin.create_math(config).unwrap().dof(), 5);

    let mut d = plugin.create_driver(config).unwrap();
    assert_eq!(d.manifest().name, "so101");
    assert!(d.connect().is_err()); // no such port

    // Disconnected: unknown state, writes rejected.
    let mut state = vec![0.0; d.manifest().state_len()];
    assert_eq!(d.read_states(&mut state, 0.0), Ok(1));
    let s = CoreState::read_from(&state).unwrap();
    assert!(s.q[0].is_nan());
    assert_eq!(s.fault_code, fault_code::COMMUNICATION_LOST);
    let mut cmd = vec![0.0; d.manifest().command_len()];
    CoreCommand::IDLE.write_to(&mut cmd).unwrap();
    assert!(d.write_command(&cmd).is_err());
}
