# rizon4 meshes

Link meshes of the Flexiv `rizon4` from the OEM's description [flexivrobotics/flexiv_description](https://github.com/flexivrobotics/flexiv_description) at commit `4345ffdffafdd09444564be620d6a577abf906f8`, license Apache-2.0 (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. `rizon4.urdf` has no mesh elements, so the files are named after the links (`base_link` is upstream `link0`).

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `base_link.stl` | `meshes/Rizon4/visual/link0.obj` | 6018 | 6018 | 0.0 |
| `link1.stl` | `meshes/Rizon4/visual/link1.obj` | 4976 | 1999 | 3.3 |
| `link2.stl` | `meshes/Rizon4/visual/link2.obj` | 4740 | 1999 | 3.0 |
| `link3.stl` | `meshes/Rizon4/visual/link3.obj` | 4934 | 2000 | 3.4 |
| `link4.stl` | `meshes/Rizon4/visual/link4.obj` | 4936 | 1999 | 2.8 |
| `link5.stl` | `meshes/Rizon4/visual/link5.obj` | 4789 | 2000 | 2.8 |
| `link6.stl` | `meshes/Rizon4/visual/link6.obj` | 7259 | 1999 | 3.7 |
| `link7.stl` | `meshes/Rizon4/visual/link7.obj` | 4934 | 2000 | 2.0 |
