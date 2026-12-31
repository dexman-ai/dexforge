#!/usr/bin/env python3
"""Import the Doosan Robotics A0509 as a DexForge URDF + meshes.

Source of truth: Doosan Robotics' own ROS 2 description
(https://github.com/DoosanRobotics/doosan-robot2, Apache-2.0), pinned to commit
``PINNED_COMMIT``: ``dsr_description2/urdf/a0509.urdf`` and the STL assets of the MuJoCo model
(``dsr_description2/mujoco_models/a0509/assets``), which are in the same link frames as the URDF.
Everything physical comes from Doosan: kinematics, link masses, centres of mass, inertia
tensors, joint limits and meshes.

Writes ``repos/dexforge-doosan/rust/src/drivers/a0509/a0509.urdf`` and one decimated STL per
link under ``meshes/`` beside it.

Deliberate changes from Doosan's file (each one is checked, not silent):

* **pi/2 rounding.** Upstream writes every quarter turn as ``1.571`` (pi/2 + 2.0e-4 rad). Joint
  rotations within ``RPY_SNAP`` of a multiple of pi/2 are set to that multiple. The ssik
  artifact classifies axes as parallel / intersecting with tolerances of 1e-8, so with the
  rounding it falls back to the general 6R solver (about 5 ms). Effect: up to 0.9 mm and
  ~1e-3 in rotation entries at the flange against the rounded file; the run prints it.
* **Wrist centre.** Upstream places ``joint_6``'s origin 0.124 m along joint 6's own axis
  from the joint 4/5 intersection. The IK-Geo spherical-wrist solvers need the three wrist
  joint origins at the intersection point, so the offset is moved after joint 6 as a fixed
  joint ``link_6 -> flange``. A shift along a joint's own axis commutes with its rotation,
  so the flange pose is unchanged (checked to 1e-12). The ``link_6`` frame therefore sits
  at the wrist centre, and its inertial origin and mesh are moved by the same 0.124 m. The
  ``flange`` frame is upstream's ``link_6`` frame: z out of the tool flange.
* **Pedestal frame.** Upstream's ``base`` link (a fixed child of ``base_link`` 0.45 m up, for
  a simulation pedestal) is not on the base -> flange chain and is removed.
* **Extras.** ``<transmission>``, ``<gazebo>``, ``<ros2_control>``, materials and collision
  elements are removed.
* **Meshes.** The MuJoCo STLs of each link (scaled mm -> m) are merged into one STL per link
  and decimated by vertex clustering (``MESH_CELL``). The URDF mesh elements have no origin.

Not provided by upstream: joint acceleration limits, an actuator model, rotor inertia, joint
friction (``friction="0"``). The A0509**s** variant (flange force/torque sensor, listed reach
903 mm against 900 mm) is not modelled: upstream has no file for it, and the sensor's mass and
length are not published there.

Usage::

    git clone --filter=blob:none --sparse --no-checkout https://github.com/DoosanRobotics/doosan-robot2 /tmp/doosan-robot2
    git -C /tmp/doosan-robot2 sparse-checkout set --no-cone /dsr_description2/urdf/a0509.urdf \\
        /dsr_description2/mujoco_models/a0509/assets/ /LICENSE
    git -C /tmp/doosan-robot2 checkout 8a17c43590f30ed21b229fa9beb0047e66def641
    python tools/import_doosan_description.py /tmp/doosan-robot2
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "8a17c43590f30ed21b229fa9beb0047e66def641"
UPSTREAM = "https://github.com/DoosanRobotics/doosan-robot2"
SRC_URDF = "dsr_description2/urdf/a0509.urdf"
SRC_MESHES = "dsr_description2/mujoco_models/a0509/assets"

ARM = "a0509"
ARM_DIR = REPO / f"repos/dexforge-doosan/rust/src/drivers/{ARM}"
URDF_OUT = ARM_DIR / f"{ARM}.urdf"
MESH_OUT = ARM_DIR / "meshes"
MESH_REF = "meshes"  # URDF mesh paths are relative to the URDF

RPY_SNAP = 5e-4  # rad: upstream's 1.571 is pi/2 + 2.04e-4
XYZ_SNAP = 1e-9  # m
MESH_CELL = 0.002  # m: vertex-clustering cell for the viewer meshes
MESH_SCALE = 1e-3  # upstream STLs are in mm
HALF_PI = math.pi / 2

BASE_LINK = "base_link"
WRIST_JOINT = "joint_6"
WRIST_LINK = "link_6"
EE_LINK = "flange"
ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
LINKS = [BASE_LINK] + [f"link_{i}" for i in range(1, 7)]
PEDESTAL_LINK, PEDESTAL_JOINT = "base", "base_link-base"


def vec(s: str | None, default: str = "0 0 0") -> np.ndarray:
    return np.array([float(x) for x in (s or default).split()])


def fmt(v) -> str:
    return " ".join(repr(float(x)) for x in v)


def rot(rpy) -> np.ndarray:
    return R.from_euler("xyz", rpy).as_matrix()  # URDF fixed-axis rpy == scipy extrinsic xyz


def transform(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot(rpy)
    t[:3, 3] = xyz
    return t


def axis_rotation(axis, q) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = R.from_rotvec(np.asarray(axis) * q).as_matrix()
    return t


def chain_fk(root: ET.Element, tip: str, q) -> np.ndarray:
    """Flange pose of the serial chain base_link -> tip at joint angles q."""
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    assert link == BASE_LINK, f"{tip} does not hang off {BASE_LINK}"
    t, k = np.eye(4), 0
    for j in reversed(chain):
        o = j.find("origin")
        t = t @ transform(vec(o.get("xyz")), vec(o.get("rpy")))
        if j.get("type") == "revolute":
            t = t @ axis_rotation(vec(j.find("axis").get("xyz")), q[k])
            k += 1
    assert k == len(ARM_JOINTS)
    return t


def snap_joint_origins(joints: dict[str, ET.Element]) -> float:
    worst = 0.0
    for j in joints.values():
        o = j.find("origin")
        if o is None:
            continue
        rpy, xyz = vec(o.get("rpy")), vec(o.get("xyz"))
        k = np.round(rpy / HALF_PI)
        nrpy = np.where(np.abs(rpy - k * HALF_PI) < RPY_SNAP, k * HALF_PI, rpy)
        nxyz = np.where(np.abs(xyz) < XYZ_SNAP, 0.0, xyz)
        change = max(np.abs(nrpy - rpy).max(), np.abs(nxyz - xyz).max())
        if change > 0:
            print(f"  snap {j.get('name'):<16s} max change {change:.2e}")
        worst = max(worst, change)
        o.set("rpy", fmt(nrpy))
        o.set("xyz", fmt(nxyz))
    return worst


def move_wrist_offset(root: ET.Element, joints, links) -> tuple[float, np.ndarray]:
    """Move joint_6's along-axis origin offset after the joint (fixed joint to `flange`).

    Returns the offset s (m) and the joint axis: the link_6 frame moves by -s along its z axis, so its inertial
    origin and mesh move by +s.
    """
    j = joints[WRIST_JOINT]
    o = j.find("origin")
    d = vec(o.get("xyz"))
    axis = vec(j.find("axis").get("xyz"))
    a_parent = rot(vec(o.get("rpy"))) @ axis
    s = float(d @ a_parent)
    off_axis = np.linalg.norm(d - s * a_parent)
    assert off_axis < 1e-12, f"{WRIST_JOINT} origin is {off_axis:.3e} m off its own axis"
    o.set("xyz", "0 0 0")
    inr = links[WRIST_LINK].find("inertial/origin")
    inr.set("xyz", fmt(vec(inr.get("xyz")) + s * axis))
    flange = ET.SubElement(root, "link", name=EE_LINK)
    fj = ET.SubElement(root, "joint", name=f"{WRIST_LINK}-{EE_LINK}", type="fixed")
    ET.SubElement(fj, "origin", xyz=fmt(s * axis), rpy="0 0 0")
    ET.SubElement(fj, "parent", link=WRIST_LINK)
    ET.SubElement(fj, "child", link=EE_LINK)
    links[EE_LINK] = flange
    print(f"  {WRIST_JOINT}: {s:.4f} m along its axis moved to {WRIST_LINK}-{EE_LINK}")
    return s, axis


def check_inertial_frames(links) -> None:
    for name, link in links.items():
        inr = link.find("inertial")
        if inr is None:
            continue
        o = inr.find("origin")
        rpy = vec(o.get("rpy") if o is not None else None)
        assert np.all(rpy == 0), f"{name}: inertial rpy {rpy} (the dynamics codegen expects 0)"


def cluster_decimate(mesh, cell: float):
    """Vertex-clustering decimation: snap vertices to a grid, merge, drop degenerate faces."""
    import trimesh

    keys = np.round(mesh.vertices / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv, mesh.vertices)
    counts = np.bincount(inv, minlength=len(uniq))[:, None]
    faces = inv[mesh.faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    out = trimesh.Trimesh(vertices=sums / counts, faces=faces[keep], process=False)
    out.remove_unreferenced_vertices()
    return out


def build_link_meshes(src: Path, wrist_shift: np.ndarray) -> dict[str, str]:
    """Merge each link's STLs (A0509_<k>_*.stl) into meshes/<link>.stl. Returns link -> path."""
    import trimesh

    if MESH_OUT.exists():
        for old in MESH_OUT.glob("*.stl"):
            old.unlink()
    MESH_OUT.mkdir(parents=True, exist_ok=True)
    refs: dict[str, str] = {}
    for k, name in enumerate(LINKS):
        files = sorted((src / SRC_MESHES).glob(f"A0509_{k}_*.stl"))
        assert files, f"no meshes for {name}"
        parts = [trimesh.load(f, force="mesh", process=False) for f in files]
        merged = trimesh.util.concatenate(parts)
        merged.apply_scale(MESH_SCALE)
        if name == WRIST_LINK:
            merged.apply_translation(wrist_shift)
        faces_in = len(merged.faces)
        merged = cluster_decimate(merged, MESH_CELL)
        merged.export(MESH_OUT / f"{name}.stl")
        refs[name] = f"{MESH_REF}/{name}.stl"
        print(f"  {name}.stl  {len(files)} parts, {faces_in} -> {len(merged.faces)} faces")
    return refs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="checkout of DoosanRobotics/doosan-robot2")
    args = ap.parse_args()
    src = args.source.resolve()
    urdf = src / SRC_URDF
    if not urdf.is_file():
        print(f"missing {urdf}", file=sys.stderr)
        return 2
    commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != PINNED_COMMIT:
        print(f"WARNING: checkout is at {commit or 'unknown'}, pinned commit is {PINNED_COMMIT}", file=sys.stderr)

    upstream = ET.parse(urdf).getroot()
    tree = ET.parse(urdf)
    root = tree.getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    actuated = [n for n, j in joints.items() if j.get("type") == "revolute"]
    assert actuated == ARM_JOINTS, f"unexpected actuated joints {actuated}"
    assert [n for n in links if n != PEDESTAL_LINK] == LINKS, f"unexpected links {list(links)}"
    check_inertial_frames(links)

    print("snapping joint origins:")
    snap = snap_joint_origins(joints)
    snapped = ET.fromstring(ET.tostring(root))  # reference for the exactness check below

    root.remove(links.pop(PEDESTAL_LINK))
    root.remove(joints.pop(PEDESTAL_JOINT))
    print("wrist:")
    s, axis = move_wrist_offset(root, joints, links)

    rng = np.random.default_rng(0)
    rewrite = rounding = 0.0
    for _ in range(2000):
        q = rng.uniform(-math.pi, math.pi, len(ARM_JOINTS))
        t = chain_fk(root, EE_LINK, q)
        rewrite = max(rewrite, np.abs(t - chain_fk(snapped, WRIST_LINK, q)).max())
        rounding = max(rounding, np.abs(t - chain_fk(upstream, WRIST_LINK, q)).max())
    assert rewrite < 1e-12, f"wrist rewrite moved the flange by {rewrite:.3e}"
    print(f"  flange vs snapped upstream link_6: {rewrite:.1e} (exact)")
    print(f"  flange vs upstream as written (1.571 rounding, snap {snap:.2e} rad): {rounding:.2e}")

    for tag in ("transmission", "gazebo", "ros2_control", "material"):
        for e in root.findall(tag):
            root.remove(e)
    for link in links.values():
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)

    print("meshes:")
    for name, ref in build_link_meshes(src, s * axis).items():
        v = ET.SubElement(links[name], "visual")
        ET.SubElement(v, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(v, "geometry"), "mesh", filename=ref)
    lic = src / "LICENSE"
    if lic.is_file():
        shutil.copyfile(lic, MESH_OUT / "LICENSE")

    note = (
        f"Derived from {UPSTREAM} ({SRC_URDF}) at commit {commit}, Apache-2.0.\n"
        "Joint rotations snapped to multiples of pi/2, joint_6's along-axis offset moved to\n"
        "link_6-flange (flange = upstream link_6 frame), pedestal frame removed, meshes merged\n"
        "per link (meshes/). Generated by tools/import_doosan_description.py; do not edit by hand."
    )
    root.insert(0, ET.Comment("\n" + note + "\n"))
    ET.indent(tree, space="  ")
    URDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    tree.write(URDF_OUT, xml_declaration=True, encoding="utf-8")
    print(f"wrote {URDF_OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
