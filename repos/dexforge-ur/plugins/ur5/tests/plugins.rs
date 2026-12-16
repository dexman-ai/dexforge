//! Load every UR plugin `cdylib` of this workspace, as an application would.
//! Build them first: `cargo build --workspace`. Connecting through each
//! plugin is in `tests/ursim.rs` (`cargo ursim`).

use dexhal::math::{ArmDriver, CoreCommand, CoreState};
use dexhal_plugin::Plugin;

fn find(stem: &str) -> Option<std::path::PathBuf> {
    let file = format!(
        "{}{stem}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let exe = std::env::current_exe().unwrap();
    exe.ancestors()
        .flat_map(|dir| [dir.join(&file), dir.join("deps").join(&file)])
        .find(|p| p.is_file())
}

#[test]
fn every_variant_loads_through_the_plugin_abi() {
    for (stem, name, gripper) in [
        ("dexforge_ur_ur5", "ur5", false),
        ("dexforge_ur_ur5_robotiq", "ur5", true),
        ("dexforge_ur_ur3e", "ur3e", false),
    ] {
        let Some(path) = find(stem) else {
            eprintln!("skipped: {stem} not built (cargo build --workspace)");
            continue;
        };
        // SAFETY: the workspace's own plugins.
        let plugin = unsafe { Plugin::load(&path) }.expect("plugin loads");
        let mut d = plugin.create_driver(b"host=127.0.0.1").unwrap();
        assert_eq!(d.manifest().name, name);
        assert_eq!(
            d.manifest().gripper_max_width.is_finite(),
            gripper,
            "{stem}"
        );
        assert!(plugin.create_driver(b"bogus").is_err());
        let math = plugin.create_math(b"").unwrap();
        drop(math);

        // Disconnected: unknown state, writes rejected.
        let mut state = vec![0.0; d.manifest().state_len()];
        assert_eq!(d.read_states(&mut state, 0.0).unwrap(), 1);
        assert!(CoreState::read_from(&state).unwrap().q[0].is_nan());
        let mut cmd = vec![0.0; d.manifest().command_len()];
        CoreCommand::IDLE.write_to(&mut cmd).unwrap();
        assert!(d.write_command(&cmd).is_err());
    }
}
