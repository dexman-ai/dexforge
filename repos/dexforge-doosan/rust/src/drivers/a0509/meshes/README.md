# A0509 meshes

Meshes of the Doosan Robotics A0509 from Doosan's own
[doosan-robot2](https://github.com/DoosanRobotics/doosan-robot2) description
(`dsr_description2/mujoco_models/a0509/assets/*.stl`, in the URDF link frames), written by
`tools/import_doosan_description.py`, which also writes `a0509.urdf`. The checked-out commit is
recorded in the URDF header. Meshes: Apache-2.0, Doosan Robotics (see `LICENSE`).

Each link's parts are merged into one STL, scaled from mm to m and decimated by vertex clustering
(2 mm cells), so the URDF mesh elements have no origin. `link_6.stl` is moved 0.124 m along its z
axis with the `link_6` frame (see the importer's notes on the wrist centre).

They are used by `tools/visualize_ik.py`. File names match the URDF link names.
