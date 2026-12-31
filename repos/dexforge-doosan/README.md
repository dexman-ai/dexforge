# dexforge-doosan

dexhal driver for the Doosan Robotics **A0509** (A-series: 6 joints, 5 kg payload, 900 mm reach), in
the same format as the other vendor crates (model, manifest, `ArmDriver`, plugin).

**Status:** the model is complete and tested (FK, Jacobian, closed-form IK, dynamics). The manifest is
provisional and the hardware I/O is not written: `connect`, `read_states` and `write_command` return
`NotSupported`. The plugin loads and simulates through a kernel. The A0509**s** (flange force/torque
sensor) is not modelled yet; see [Open items](#open-items).

Layout:
- `rust/` - the `dexforge-doosan-core` crate (no_std model; `std` for host I/O)
  - `src/drivers/a0509/` - `a0509.urdf` and `meshes/` (from Doosan's description, below),
    `arm.rs` and `generated_dynamics.rs` (generated), `ik_solver.rs` (hand-translated closed form),
    `driver.rs` (stub I/O), `codegen/` (ssik artifact and the dataset scripts), `test_data.bin`
    (ssik IK reference), `dynamics_test_data.bin` (Pinocchio reference) and `path_test_data.bin`
    (end-to-end path reference, below)
  - `manifest.yaml` - dexhal manifest
- `plugins/a0509/` - the `cdylib` dexhal plugin `dexforge_doosan_a0509`, and its tests

The plugin tests load the built `cdylib` as a host does. `tracks_a_cartesian_path_like_pinocchio`
runs it end to end: `ik_one` (near) tracks a 10 cm circle and a 30 cm vertical line, seeded by the
previous solution. The joint path must match the ssik reference IK, every solution must close its
target, and the plugin's inverse dynamics and gravity along the path must match Pinocchio, all to
1e-9. The reference comes from `codegen/generate_path_test_data.py`, which uses Pinocchio's
g = 9.81. dexhal's default is standard gravity (9.80665), so the test sets 9.81 through the ABI.

```sh
cargo test --manifest-path repos/dexforge-doosan/Cargo.toml                       # model, manifest, plugin ABI
cargo build --release --manifest-path repos/dexforge-doosan/Cargo.toml --workspace  # plugin dylib
cargo test --release --manifest-path repos/dexforge-doosan/rust/Cargo.toml --test perf -- --ignored --nocapture
```

## Where the model comes from

`tools/import_doosan_description.py` takes `dsr_description2/urdf/a0509.urdf` and the MuJoCo STLs from
Doosan's [doosan-robot2](https://github.com/DoosanRobotics/doosan-robot2) (Apache-2.0), pinned to
commit `8a17c43`, and writes `a0509.urdf` and `meshes/`. Kinematics, masses, centres of mass, inertias
and joint limits are Doosan's. The importer changes three things, and checks each one:

1. **pi/2 rounding.** Upstream writes every quarter turn as `1.571` (pi/2 + 2.0e-4 rad). With the
   rounding, ssik does not see the parallel and intersecting axes and falls back to the general 6R
   solver (`ikgeo.general_6r`, about 5 ms in Python). Snapping moves the flange by up to 0.9 mm
   against the rounded file; the real arm is assumed to be pi/2 exactly.
2. **Wrist centre.** Upstream puts `joint_6`'s origin 0.124 m along joint 6's own axis from the wrist
   centre, and ssik's spherical-wrist test needs the three wrist origins at that point. The offset is
   moved after joint 6 as the fixed joint `link_6 -> flange`. A shift along a joint's axis commutes
   with its rotation, so the flange pose is unchanged (checked to 1e-12 over 2000 poses); `link_6`'s
   inertial origin and mesh move with its frame. `flange` is upstream's `link_6` frame (z out of the
   tool flange) and is the end-effector link.
3. **Pedestal frame.** Upstream's `base` link (0.45 m above `base_link`, for a simulation pedestal) is
   off the base -> flange chain and removed.

The arm is then Puma-class without offsets (joints 1/2 intersect, 2/3 parallel, 4/5/6 meet at the
wrist centre), and ssik picks the tier-0 closed form `ikgeo.spherical_two_parallel`: at most 8
solutions, 2.6 us for `ik_all` in Rust. `ik_solver.rs` is the artifact's `_solve_algebraic` with its
rounding residue folded to exact zeros and ones (checked symbolically, and against the 500-pose ssik
dataset, all with 8 solutions). The dynamics match Pinocchio on the same URDF to 1e-9.

Regenerate after an upstream change (pin the new commit in the importer first):

```sh
python tools/import_doosan_description.py /path/to/doosan-robot2
D=repos/dexforge-doosan/rust/src/drivers/a0509
python codegen/ssik_artifact.py build --urdf $D/a0509.urdf --base base_link --ee flange --out $D/codegen/a0509_ik.py
python codegen/scaffold.py --oem doosan --arm a0509 --urdf $D/a0509.urdf --base base_link --ee flange \
    --artifact $D/codegen/a0509_ik.py --only arm.rs
python codegen/generate_dynamics.py --artifact $D/codegen/a0509_ik.py --urdf $D/a0509.urdf \
    --base base_link --ee flange --arm a0509 --output $D/generated_dynamics.rs
python $D/codegen/generate_test_data.py
python codegen/generate_dynamics_test_data.py --urdf $D/a0509.urdf --base base_link --ee flange \
    --output-dir $D --arm a0509 --samples 1000 --seed 0
python $D/codegen/generate_path_test_data.py
```

If the artifact's `_solve_algebraic` changes, re-port `ik_solver.rs` by hand (see its module docs).

## Open items

- **Hardware I/O.** The intended path is Doosan's real-time external control (DRFL: `servoj_rt` /
  `speedj_rt` / `read_data_rt` over UDP at 1 kHz). DRFL is a C++ SDK, so per `codegen/new_driver.md`
  it goes in a separate `io` wrapper crate (the only place `unsafe` is allowed), with the driver crate
  staying `forbid(unsafe_code)`. Needs: the controller firmware version and whether real-time control
  is enabled, the host OS (DRFL ships for Linux and Windows), DRFL's licence terms, and Doosan's
  emulator for tests (the equivalent of URSim).
- **Manifest.** `control_freq_hz`, `control_modes` and the latency cycles are marked PROVISIONAL;
  acceleration limits are placeholders (15 rad/s^2, as for UR), because Doosan's description has none.
- **A0509s.** The s variant adds a flange force/torque sensor (110 N / 11 N*m); Doosan lists its
  reach as 903 mm against 900 mm. Modelling it needs the sensor's mass, centre of mass and length,
  which Doosan's description does not include. It would be a second arm or variant on this model.
- **Frames on the controller.** The base frame (`base_link`, floor of the base) and the flange frame
  are assumed to match the controller's base and flange coordinates; check on the arm.
