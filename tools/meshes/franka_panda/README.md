# franka_panda meshes

Link meshes of the Franka Robotics `franka_panda` from the OEM's description [Gepetto/example-robot-data](https://github.com/Gepetto/example-robot-data) at commit `6249cab1cdffa4fadb9a53dda964a50d79c5eaaf`, license Apache-2.0 (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. These are Franka's franka_description meshes as packaged by example-robot-data, the description `franka_panda.urdf` was generated from. The collision meshes are used (the visual ones are COLLADA); `hand` and `finger` are the gripper past `ee_link`.

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `link0.stl` | `robots/panda_description/meshes/collision/link0.stl` | 200 | 200 | 0.0 |
| `link1.stl` | `robots/panda_description/meshes/collision/link1.stl` | 300 | 300 | 0.0 |
| `link2.stl` | `robots/panda_description/meshes/collision/link2.stl` | 300 | 300 | 0.0 |
| `link3.stl` | `robots/panda_description/meshes/collision/link3.stl` | 300 | 300 | 0.0 |
| `link4.stl` | `robots/panda_description/meshes/collision/link4.stl` | 300 | 300 | 0.0 |
| `link5.stl` | `robots/panda_description/meshes/collision/link5.stl` | 300 | 300 | 0.0 |
| `link6.stl` | `robots/panda_description/meshes/collision/link6.stl` | 200 | 200 | 0.0 |
| `link7.stl` | `robots/panda_description/meshes/collision/link7.stl` | 200 | 200 | 0.0 |
| `hand.stl` | `robots/panda_description/meshes/collision/hand.stl` | 200 | 200 | 0.0 |
| `finger.stl` | `robots/panda_description/meshes/collision/finger.stl` | 32 | 32 | 0.0 |
