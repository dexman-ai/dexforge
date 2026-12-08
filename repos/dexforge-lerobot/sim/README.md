# SO-ARM101 in the simulator

`arms.json` describes the arm to the simulator; `bindings/` builds its math. The gripper jaw is not
simulated, and the home pose has the tool pointing forward.

```sh
cd repos/dexforge-lerobot/sim/bindings && maturin develop --release   # installs `dexforge_lerobot`
python tools/sim.py --arm so101 --headless                            # from the dexforge root
```

## Why its settings differ from the defaults

* **`full_mass`**: computed torque with the full mass matrix instead of its diagonal. Diagonal-mass
  gains ignore the inertial coupling between joints, which is mild for a UR arm at 500 Hz but not for
  the light SO-101 at 100 Hz: with them 8 of 30 random workspace targets never settled at 8 rad/s
  (5 of 30 even at 4 rad/s), while computed torque settled all of them at every natural frequency tried
  up to 30 rad/s (`tools/tests/test_sim_so101.py` keeps a regression).
* **`ik_tolerance`** (position m, orientation rad): a five-joint arm reaches a 5-D subset of SE(3), so a
  pose from a camera, a teleop device or a typed command is almost never exactly reachable. The sim
  moves to the nearest reachable configuration (`ik_project`), reports what it reached in `tcp_pose`,
  and rejects a command that misses by more. These numbers are a simulation default, not a property of
  the hardware.
