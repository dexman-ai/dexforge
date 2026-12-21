# SO-ARM101 on dexforge: how the arm was generated, and what went wrong

Branch `so101`, December 2026, merged with `main`. The crate README ([README.md](README.md)) is the reference for layout and
regeneration commands; this note covers the route taken and the problems met on it.

## What was built

The SO-ARM101 (Hugging Face LeRobot / TheRobotStudio SO-ARM100) is now a dexforge vendor crate,
`dexforge-lerobot`, in the same driver format as the UR arms (model, manifest, `ArmDriver`, plugin). The
driver talks to the servos itself; the port and calibration of a particular arm are passed in at load time. Camera, grasping
and calibration tools live outside dexforge, in the separate `so101-hardware` repository.

1. **Import.** `tools/import_so101_description.py` takes the pinned upstream `so101_new_calib.urdf` (Apache-2.0)
   and writes `so101.urdf` plus one decimated STL per link (`so101/meshes/`, for the viewer).
2. **Chain.** `make_chain.py` reads the URDF and writes the five-joint chain in the layout the dynamics
   generator expects.
3. **Generation.** `codegen/generate_dynamics.py` emits `generated_dynamics.rs` (FK, Jacobian, gravity, mass
   matrix, Coriolis by recursive Newton-Euler, inverse dynamics).
4. **Hand-written layer.** `model.rs` adds numeric IK on top, with `arm.rs` and `driver.rs` giving the `ArmModel`
   and driver contract, and `plugins/so101` exporting the driver as a run-time plugin.
5. **Jaw.** The gripper jaw (motor 6) is not one of the five joints. The driver carries it the way the UR driver
   carries its gripper: `vendor.rs` parses the manifest's `so101:` section, and `convert.rs` (`GripperScale`)
   converts width, speed and force to servo counts.

## Problems and how they were resolved

**1. A 5-joint arm does not fit a generator built for 6R.** The first version padded the arm with a zero-offset
virtual wrist joint so ssik's closed-form 6R solver would run, then restricted every result back to five joints.
It worked but was a workaround at every layer: a fake joint, a separate 6R driver crate and `q6` padding in the
dynamics. The second version dropped all of it. The kinematics and dynamics generators work for any joint count,
so they now run on the real five-joint chain, and IK became numeric.
- *Cost:* about 19 us per `solve`, against about 4.5 us for the closed form.
- *Cost:* completeness is measured (0 of 6604 branches missed over 3300 brute-force poses, including poses near
  the pan axis), not proved. The ignored test `stress_completeness` repeats the check.

**2. Numeric IK was slow at first.** Spread starting points cost 235 us per solve. The arm is a pan joint, a
planar three-link chain and a roll, so starts can be computed from the target (pan from azimuth, pitch sum and
roll from orientation, two elbow branches from the law of cosines). That gives 4 starts per target (8 near the pan
axis) and about 20 us. `solve_nearest` dropped from 24 to 8 fallback starts (266 us to 137 us for an unreachable
target).

**3. Upstream URDF noise and non-physical entries.** The upstream file rounds pi/2 to `1.5708` and carries offsets of
1e-9 to 1e-17 m. That breaks the axis-parallel and intersecting classification (tolerance 1e-8) and makes the
SymPy dynamics compile far slower. It also gives `gripper_frame_link` a 1e-9 kg mass with a zero inertia tensor,
which is not a physical inertia. The importer snaps the noise (at most 3.7e-6 rad), strips the frame link's inertial and folds the jaw's mass into
`gripper_link`, because the base-to-flange dynamics would otherwise ignore the jaw branch. To keep these edits
honest, the Pinocchio ground truth is generated from the *unmodified* upstream URDF with the jaw locked, so any
error the edits introduce shows up in the tests. Measured: FK within 1.6e-5, torques within 4.3e-6 N*m.

**4. Five joints cannot reach most poses.** A 5-joint arm reaches a 5-D subset of SE(3). At the default tolerance
(1e-5), only about 1.5% of targets 1 mm / 0.6 deg off the reachable set solve exactly; a loosened policy admits
about 97%. `solve` therefore stays strict, and a separate `solve_nearest` returns the closest reachable
configuration with its error, so the caller decides what is close enough.

**5. Review found a real bug after the first push.**
- *NaN accepted as a solution.* IK refinement minimises a 12-entry residual that never reads the target's bottom
  row, but the closure check sums the full 4x4. A NaN in that row gave NaN, and `NaN > tol` is false, so the check
  passed. The fix is an explicit finiteness check in `solve`, plus the same guard in `solve_nearest`, which the
  review did not flag but had the same hole. A regression test covers NaN and infinity in several entries.

**6. Merges with `main`.** The first changed the IK interface: `main` replaced `flange_solve` / `ik_nearest` with
`flange_all`, `flange_one` and `ik_one`, and `solve_one` was added to `model.rs` (Fast polishes the seed, Near picks
the nearest enumerated solution). The second took `main`'s version of the arm as it stands: the driver in the UR
format (`read_states`, plugin), meshes next to the driver, the shared dataset loaders and no physics simulator.

**7. Scope trim.** The live-arm bridge and probe were built and exercised on a real follower, then moved out so the
crate matches the other arms (model, driver contract, no hardware tooling).

## Still open

| Item | Status |
| :--- | :--- |
| Manifest values | `velocity` is 45 deg/s, the most ever commanded on the real arm, not an STS3215 rating; `effort` is a CAD placeholder. Rate, dispatch latency and acceleration are assumed. |
| Hardware I/O | The servo driver is written and tested against simulated servos; on a real arm it has done one slow move from rest to a raised pose and cycled the empty jaw. Joints stop up to 2.4 deg short of their goal. `gripper_has_object` is not reported. |
| Jaw values | The `so101:` endpoints are one arm's calibration; width, force and speed ranges are assumed. |
| Calibration | Zero offsets follow LeRobot's `new_calib`; nothing measures a specific arm, and there is no hand-eye calibration. |
