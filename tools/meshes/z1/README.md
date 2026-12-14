# z1 meshes

Link meshes of the Unitree Robotics `z1` from the OEM's description [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) at commit `42af0795621533717003885bdcbe1c88266a1ce4`, license BSD-3-Clause (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. The collision STLs are used: they are the same detailed parts as the visual `.dae` files, without needing a COLLADA reader.

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `z1_Link00.stl` | `robots/z1_description/meshes/collision/z1_Link00.STL` | 16372 | 4000 | 1.6 |
| `z1_Link01.stl` | `robots/z1_description/meshes/collision/z1_Link01.STL` | 56264 | 4000 | 2.0 |
| `z1_Link02.stl` | `robots/z1_description/meshes/collision/z1_Link02.STL` | 26124 | 4000 | 2.4 |
| `z1_Link03.stl` | `robots/z1_description/meshes/collision/z1_Link03.STL` | 33580 | 4000 | 2.2 |
| `z1_Link04.stl` | `robots/z1_description/meshes/collision/z1_Link04.STL` | 25276 | 2000 | 1.6 |
| `z1_Link05.stl` | `robots/z1_description/meshes/collision/z1_Link05.STL` | 18030 | 2000 | 1.2 |
| `z1_Link06.stl` | `robots/z1_description/meshes/collision/z1_Link06.STL` | 2290 | 2290 | 0.0 |
