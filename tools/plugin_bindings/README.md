# plugin bindings

`dexforge_plugin.PluginMath`: Python access to the model of any arm, through its dexhal
driver plugin. Used by `tools/visualize_ik.py` and `tools/tests`. It is **not** part of the
OEM crates, and it is compiled against none of them: nothing in `repos/` needs Python at
build or test time.

```
cd tools/plugin_bindings && maturin develop --release     # installs `dexforge_plugin`
cargo build --release --workspace --manifest-path repos/dexforge-ur/Cargo.toml   # the UR plugins
python -m pytest tools/tests -q
python tools/visualize_ik.py --arm ur5   # browser viewer; needs `pip install viser`
```

`PluginMath(path, config="")` loads a plugin (`repos/<oem>/plugins/<arm>`, built with
`cargo build --release`) through `dexhal_plugin`, exactly as the dexzero kernel loads its
planner model, and exposes `dof`, `is_calibrated`, `fk_pose`, `ik_one` and `ik_all`. `config`
is the same blob as the kernel's `[arm] params` (for example `model=<file>` for a calibrated
UR). One build serves every arm, so the viewer shows the kernel's IK for all of them.

The tests check each built plugin against the arm's ssik reference dataset
(`test_data.bin`). They skip an arm whose plugin is not built; set
`DEXFORGE_REQUIRE_PLUGINS=1` (CI does) to fail instead when the UR plugins are missing.
