# rizon10 meshes

Link meshes of the Flexiv `rizon10` from the OEM's description [flexivrobotics/flexiv_description](https://github.com/flexivrobotics/flexiv_description) at commit `4345ffdffafdd09444564be620d6a577abf906f8`, license Apache-2.0 (see `LICENSE`).

Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) to the fewest triangles, from 2000 doubling, within 1 mm of the original surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; 0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's last link and the gripper fixed past it) are included. The visual meshes are used: the collision meshes are coarse hulls. `ring` is the unit ring that `rizon10.urdf` scales per joint.

| File | Upstream | Triangles in | Triangles out | Deviation (mm) |
|---|---|---|---|---|
| `link0.stl` | `meshes/Rizon10/visual/link0.obj` | 4917 | 2000 | 3.5 |
| `link1.stl` | `meshes/Rizon10/visual/link1.obj` | 5336 | 2000 | 4.2 |
| `link2.stl` | `meshes/Rizon10/visual/link2.obj` | 5500 | 1999 | 4.0 |
| `link3.stl` | `meshes/Rizon10/visual/link3.obj` | 5246 | 2000 | 3.9 |
| `link4.stl` | `meshes/Rizon10/visual/link4.obj` | 5100 | 2000 | 3.2 |
| `link5.stl` | `meshes/Rizon10/visual/link5.obj` | 5275 | 1999 | 2.9 |
| `link6.stl` | `meshes/Rizon10/visual/link6.obj` | 7259 | 1999 | 3.7 |
| `link7.stl` | `meshes/Rizon10/visual/link7.obj` | 4934 | 2000 | 2.0 |
| `ring.stl` | `meshes/Rizon10/visual/ring.obj` | 124 | 124 | 0.0 |
