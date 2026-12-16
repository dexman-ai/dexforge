# Third-party notices

## ssik (IK algorithm translation)

Parts of `dexhal` IK solvers are translated from ssik.

- Source: https://github.com/personalrobotics/ssik
- License: BSD-3-Clause
- Copyright (c) 2026, Siddhartha Srinivasa

## Upstream URDF models

The kinematic and inertial models in `repos/*/rust/src/drivers/*/*.urdf` derive from these upstream packages.

| Driver | Upstream | License |
| :--- | :--- | :--- |
| `franka_panda` | franka_description (frankarobotics) | Apache-2.0 |
| `ur5` | Universal_Robots_ROS2_Description (UniversalRobots) | BSD-3-Clause |
| `ur3e` | Universal_Robots_ROS2_Description (UniversalRobots), `ur_type:=ur3e`; meshes in `repos/dexforge-ur/rust/src/drivers/ur3e/meshes/` | BSD-3-Clause |
| `z1` | unitree_ros | BSD-3-Clause |
| `piper` | piper_ros (agilexrobotics) | MIT |
| `rizon4`, `rizon10` | flexiv_description (flexivrobotics) | Apache-2.0 |
| `xarm7` | xArm-Developer/xarm_ros (UFACTORY, Copyright 2018) | BSD-3-Clause |
| `so101` | SO-ARM100 (TheRobotStudio), `Simulation/SO101/so101_new_calib.urdf`; meshes in `repos/dexforge-lerobot/rust/src/so101/meshes/` | Apache-2.0 |

## Viewer meshes

The link meshes in each driver's `meshes/` folder (used by `tools/visualize_ik.py`) come from the same
upstream packages. Each folder carries the upstream `LICENSE` and a `README.md` with the
source commit and any modification.

| Folder | Upstream | Written by | License |
| :--- | :--- | :--- | :--- |
| `ur5`, `ur3e` | Universal_Robots_ROS2_Description (UniversalRobots) | `tools/import_ur_description.py` | BSD-3-Clause |
| `so101` | SO-ARM100 (TheRobotStudio) | `tools/import_so101_description.py` | Apache-2.0 |
| `franka_panda` | example-robot-data (Gepetto), from franka_description | `tools/fetch_arm_meshes.py` | Apache-2.0 |
| `piper` | Piper_ros (agilexrobotics) | `tools/fetch_arm_meshes.py` | MIT |
| `rizon4`, `rizon10` | flexiv_description (flexivrobotics) | `tools/fetch_arm_meshes.py` | Apache-2.0 |
| `xarm7` | xarm_ros (xArm-Developer) | `tools/fetch_arm_meshes.py` | BSD-3-Clause |
| `z1` | unitree_ros (unitreerobotics) | `tools/fetch_arm_meshes.py` | BSD-3-Clause |
