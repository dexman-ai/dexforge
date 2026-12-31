//! Load the built `cdylib` as an application would. Never opens a connection.

use dexhal::math::{ArmDriver, ArmError, ArmMath, CoreCommand, IkKind, MAX_DOF};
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

fn load_plugin() -> Plugin {
    let file = format!(
        "{}dexforge_doosan_a0509{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let path = find_cdylib(&file).expect("cargo builds the cdylib with its tests");
    // SAFETY: the workspace's own plugin.
    unsafe { Plugin::load(&path) }.expect("plugin loads")
}

#[test]
fn loads_through_the_plugin_abi() {
    let plugin = load_plugin();

    // The model works without hardware (simulation uses only the manifest and the model).
    let math = plugin.create_math(b"").unwrap();
    assert_eq!(math.dof(), 6);

    let mut d = plugin.create_driver(b"").unwrap();
    assert_eq!(d.manifest().name, "a0509");
    assert_eq!(d.manifest().control_freq_hz, 1000);

    // Hardware I/O is not implemented yet: every call refuses cleanly.
    assert_eq!(d.connect(), Err(ArmError::NotSupported));
    let mut state = vec![0.0; d.manifest().state_len()];
    assert_eq!(d.read_states(&mut state, 0.0), Err(ArmError::NotSupported));
    let mut cmd = vec![0.0; d.manifest().command_len()];
    CoreCommand::IDLE.write_to(&mut cmd).unwrap();
    assert_eq!(d.write_command(&cmd), Err(ArmError::NotSupported));
}

/// The Pinocchio path reference: `target (7) | q (6) | qd (6) | qdd (6) | tau (6) | gravity (6)` per
/// row, written by `rust/src/drivers/a0509/codegen/generate_path_test_data.py` (see its docs).
static PATH_DATA: &[u8] = include_bytes!("../../../rust/src/drivers/a0509/path_test_data.bin");

fn path_rows() -> Vec<[f64; 37]> {
    let rows = u32::from_le_bytes(PATH_DATA[0..4].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(PATH_DATA[4..8].try_into().unwrap()) as usize;
    assert_eq!(cols, 37);
    assert_eq!(PATH_DATA.len(), 8 + rows * cols * 8);
    (0..rows)
        .map(|r| {
            let mut row = [0.0; 37];
            for (c, v) in row.iter_mut().enumerate() {
                let o = 8 + (r * cols + c) * 8;
                *v = f64::from_le_bytes(PATH_DATA[o..o + 8].try_into().unwrap());
            }
            row
        })
        .collect()
}

fn padded(v: &[f64]) -> [f64; MAX_DOF] {
    let mut out = [0.0; MAX_DOF];
    out[..v.len()].copy_from_slice(v);
    out
}

/// End to end through the plugin ABI, as a planner uses it: track a Cartesian path (a 10 cm
/// circle, then a 30 cm vertical line) with `ik_one` (near), seeded by the previous solution.
/// The joint path must match the ssik reference IK, every solution must close its target, and
/// the plugin's inverse dynamics and gravity along the path must match Pinocchio on the URDF.
#[test]
fn tracks_a_cartesian_path_like_pinocchio() {
    let rows = path_rows();
    assert!(rows.len() > 300);
    let plugin = load_plugin();
    let mut math = plugin.create_math(b"").unwrap();
    math.apply_gravity([0.0, 0.0, -9.81]).unwrap(); // the reference's gravity (Pinocchio's default)

    let (mut q_err, mut close, mut step, mut tau_err, mut g_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut q = padded(&rows[0][7..13]);
    for (k, row) in rows.iter().enumerate() {
        let target: [f64; 7] = row[..7].try_into().unwrap();
        let qn = math
            .ik_one(&target, &q, IkKind::Near)
            .unwrap_or_else(|| panic!("sample {k}: ik_one found no solution"));
        step = step.max((0..6).map(|i| (qn[i] - q[i]).abs()).fold(0.0, f64::max));
        q = qn;
        q_err = q_err.max((0..6).map(|i| (q[i] - row[7 + i]).abs()).fold(0.0, f64::max));

        let p = math.forward_kinematics(&q).unwrap();
        let pos = ((p[0] - target[0]).powi(2) + (p[1] - target[1]).powi(2) + (p[2] - target[2]).powi(2)).sqrt();
        // Rotation angle ~ 2 |q_fk - (+-)q_target| for small angles (acos near 1 is too coarse).
        let diff = |sign: f64| (0..4).map(|i| (p[3 + i] - sign * target[3 + i]).powi(2)).sum::<f64>().sqrt();
        close = close.max(pos).max(2.0 * diff(1.0).min(diff(-1.0))); // m and rad

        // Dynamics at the reference state, so the comparison does not depend on the IK above.
        let (qr, qd, qdd) = (padded(&row[7..13]), padded(&row[13..19]), padded(&row[19..25]));
        let tau = math.inverse_dynamics_padded(&qr, &qd, &qdd).unwrap();
        let g = math.dynamics_padded(&qr, &qd).unwrap().g_vector;
        for i in 0..6 {
            tau_err = tau_err.max((tau[i] - row[25 + i]).abs());
            g_err = g_err.max((g[i] - row[31 + i]).abs());
        }
    }
    assert!(q_err < 1e-9, "joint path differs from the ssik reference by {q_err:.3e} rad");
    assert!(close < 1e-9, "ik_one misses a target by {close:.3e}");
    assert!(step < 0.05, "joint path jumps by {step:.3e} rad between samples");
    assert!(tau_err < 1e-9, "inverse dynamics differ from Pinocchio by {tau_err:.3e} N*m");
    assert!(g_err < 1e-9, "gravity differs from Pinocchio by {g_err:.3e} N*m");
}
