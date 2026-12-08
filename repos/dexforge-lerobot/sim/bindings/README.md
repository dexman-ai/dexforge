# sim bindings (LeRobot)

Sim-only Python bindings of the generated SO-ARM101 math, used by the simulator. The shared code is
`tools/simkit`, built here for this vendor's arms. Not part of the OEM crates.

```
cd repos/dexforge-lerobot/sim/bindings && maturin develop --release   # installs `dexforge_lerobot`
python -m pytest tools/tests -q                                        # from the dexforge root
```

Exposes `dexforge_lerobot.so101` (`fk`, `solve`, `fk_pose`, `ik_one`, `jacobian`, `gravity`,
`mass_matrix`, `coriolis`, `inverse_dynamics`, `manifest`, `standard_gravity`) and the buffer layouts
`state_layout()` / `command_layout()`. The arm is the five-joint SO-ARM101 (gripper excluded).
