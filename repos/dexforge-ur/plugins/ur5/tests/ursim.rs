//! Connect through each plugin `cdylib` (as an application would) to a UR
//! controller. Built only with the `ursim` feature (`cargo ursim`); build the
//! plugins first (`cargo build --workspace`). `UR_HOST` selects the
//! controller (default 127.0.0.1: URSim in local Docker / WSL).

use dexhal::math::{ArmDriver, CoreCommand, CoreState};
use dexhal_plugin::Plugin;

fn find(stem: &str) -> std::path::PathBuf {
    let file = format!(
        "{}{stem}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let exe = std::env::current_exe().unwrap();
    exe.ancestors()
        .flat_map(|dir| [dir.join(&file), dir.join("deps").join(&file)])
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("{file} not built (cargo build --workspace)"))
}

#[test]
fn every_variant_connects_through_the_plugin_abi() {
    let host = std::env::var("UR_HOST")
        .ok()
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "127.0.0.1".into());
    // URSim has no Robotiq gripper, so `dexforge_ur_ur5_robotiq` can't connect.
    for stem in ["dexforge_ur_ur5", "dexforge_ur_ur3e"] {
        // SAFETY: the workspace's own plugins.
        let plugin = unsafe { Plugin::load(&find(stem)) }.expect("plugin loads");
        let mut d = plugin
            .create_driver(format!("host={host}").as_bytes())
            .unwrap();
        let mut state = vec![0.0; d.manifest().state_len()];
        let mut cmd = vec![0.0; d.manifest().command_len()];
        CoreCommand::IDLE.write_to(&mut cmd).unwrap();
        d.connect().expect("connect through the plugin");
        for _ in 0..50 {
            d.write_command(&cmd).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        d.read_state(&mut state).unwrap();
        let s = CoreState::read_from(&state).unwrap();
        assert!(s.q[..6].iter().all(|v| v.is_finite()), "{stem}");
        assert_eq!(s.fault_code, 0.0, "{stem}");
        assert!(
            s.host_timestamp.is_finite(),
            "{stem}: host clock passed through"
        );
        d.disconnect().unwrap();
    }
}
