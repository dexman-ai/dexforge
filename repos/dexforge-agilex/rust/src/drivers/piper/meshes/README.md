# piper meshes

Link meshes of the AgileX Robotics `piper` from the OEM's description [agilexrobotics/Piper_ros](https://github.com/agilexrobotics/Piper_ros) at commit `ac41fcbcdda598f01b51cf6175ed9a24d0dacadc`, license MIT (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. `gripper_base` and the fingers `link7`/`link8` are the gripper fixed past `link6`.

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `base_link.stl` | `src/piper_description/meshes/base_link.STL` | 12146 | 4000 | 2.5 |
| `link1.stl` | `src/piper_description/meshes/link1.STL` | 8954 | 2000 | 2.5 |
| `link2.stl` | `src/piper_description/meshes/link2.STL` | 73166 | 16000 | 4.0 |
| `link3.stl` | `src/piper_description/meshes/link3.STL` | 36914 | 8000 | 2.9 |
| `link4.stl` | `src/piper_description/meshes/link4.STL` | 17558 | 3999 | 1.9 |
| `link5.stl` | `src/piper_description/meshes/link5.STL` | 16672 | 4000 | 1.9 |
| `link6.stl` | `src/piper_description/meshes/link6.STL` | 1176 | 1176 | 0.0 |
| `link7.stl` | `src/piper_description/meshes/link7.STL` | 2086 | 2086 | 0.0 |
| `link8.stl` | `src/piper_description/meshes/link8.STL` | 2086 | 2086 | 0.0 |
| `gripper_base.stl` | `src/piper_description/meshes/gripper_base.STL` | 12988 | 4000 | 1.8 |
