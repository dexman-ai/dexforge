# xarm7 meshes

Link meshes of the UFACTORY `xarm7` from the OEM's description [xArm-Developer/xarm_ros](https://github.com/xArm-Developer/xarm_ros) at commit `64ee0e91d4f2cc38b69c6650f0328d7fc7e494af`, license BSD-3-Clause (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. Upstream renamed `base.STL`/`link_<i>.STL` (the names in `xarm7.urdf`) to `link_base.stl`/`link<i>.stl` in 97f7c85e79 without changing their content.

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `base.stl` | `xarm_description/meshes/xarm7/visual/link_base.stl` | 6094 | 2000 | 3.0 |
| `link_1.stl` | `xarm_description/meshes/xarm7/visual/link1.stl` | 3682 | 3682 | 0.0 |
| `link_2.stl` | `xarm_description/meshes/xarm7/visual/link2.stl` | 4510 | 2000 | 2.6 |
| `link_3.stl` | `xarm_description/meshes/xarm7/visual/link3.stl` | 4740 | 2000 | 2.2 |
| `link_4.stl` | `xarm_description/meshes/xarm7/visual/link4.stl` | 4872 | 2000 | 2.4 |
| `link_5.stl` | `xarm_description/meshes/xarm7/visual/link5.stl` | 4580 | 2000 | 2.2 |
| `link_6.stl` | `xarm_description/meshes/xarm7/visual/link6.stl` | 7986 | 1999 | 2.0 |
| `link7.stl` | `xarm_description/meshes/xarm7/visual/link7.stl` | 4632 | 2000 | 1.3 |
