#!/usr/bin/env python3
"""Visualize DexForge FK/IK for an arm in the browser with viser.

FK and IK go through the arm's dexhal driver plugin (``repos/<oem>/plugins/<arm>``,
built as a ``.dll``/``.so``/``.dylib``), loaded with ``dexhal_plugin`` exactly as the
dexzero kernel loads its planner model, so the viewer runs the kernel's IK
(``ik_all``), TCP offset and calibration (``--config``, e.g. ``model=<file>``).
The loader is ``dexforge_plugin.PluginMath`` from ``tools/plugin_bindings``; it works for
any arm's plugin. The arm is drawn from the driver's URDF kinematic chain, in
the model's base frame. Links use the meshes in ``tools/meshes/<arm>`` when
present (``tools/fetch_arm_meshes.py`` fetches the OEM meshes for most arms),
otherwise lines and spheres (``--capsules`` forces those).

Build the plugin first, e.g. ``cargo build --release -p dexforge-ur-ur5-plugin``
in ``repos/dexforge-ur``; ``--plugin`` overrides the search of
``repos/<oem>/target/{release,debug}``.

Interactive (opens a viser server; browse to http://localhost:8080)::

    python tools/visualize_ik.py --arm ur5

    Drag the target gizmo to move/rotate it; IK is re-solved live through the
    plugin's ``ik_all`` (the kernel's IK query) seeded with the shown
    configuration, so the solution with the least joint travel is kept. Buttons: previous / next IK solution,
    new random reachable target. Every jump (a joint moving more than
    ``--jump-threshold`` rad between shown solutions) is logged to the console
    with its cause, the joints that moved and both configurations.

Checks only (no server; exit code 1 on a mismatch)::

    python tools/visualize_ik.py --arm ur5 --check --seed 0

Checks (printed): URDF-chain FK vs. the plugin's FK, the FK error of each
``ik_all`` solution for a random target, that a seeded ``ik_all`` returns them
in order of joint travel from the seed, and that ``ik_one`` (near) follows a
seed close to the true configuration.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "codegen"))

import generate_dynamics as gd  # noqa: E402

_LINK_RADIUS = 0.022
_JOINT_RADIUS = 0.032
_AXIS_LEN = 0.08
_FK_TOL = 1e-4
_MESH_ROOT = _REPO_ROOT / "tools" / "meshes"
_PALETTE = [(190, 190, 200), (90, 140, 215)]

_REPOS = _REPO_ROOT / "repos"
_PLUGIN_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


@dataclass
class Arm:
    name: str
    chain: List["gd.UrdfJoint"]
    limits: List[Tuple[float, float]]
    math: object  # dexforge_plugin.PluginMath
    plugin: Path
    base_link: str = ""
    # link name -> (stl path, pos, rpy) for links that have a local mesh
    meshes: dict = field(default_factory=dict)
    # (link, parent link, parent-to-link transform) of the links hanging off the chain
    # (a gripper or hand), parents first, posed with their joints at rest
    attached: list = field(default_factory=list)

    @property
    def dof(self) -> int:
        return len(self.limits)

    def fk(self, q) -> np.ndarray:
        """TCP pose (4x4, base frame) from the plugin model."""
        p = self.math.fk_pose(list(map(float, q)))
        return pose_to_tf(p[:3], [p[6], p[3], p[4], p[5]])


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_endpoints(driver_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    solver = driver_dir / "ik_solver.rs"
    if not solver.is_file():
        return None, None
    src = solver.read_text(encoding="utf-8")
    base = re.search(r'BASE_LINK:\s*&str\s*=\s*"([^"]+)"', src)
    ee = re.search(r'EE_LINK:\s*&str\s*=\s*"([^"]+)"', src)
    return (base.group(1) if base else None, ee.group(1) if ee else None)


def _joint_limits(urdf: Path) -> dict:
    import xml.etree.ElementTree as ET

    limits = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("lower") is not None:
            limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return limits


def _link_meshes(urdf: Path, name: str, drawn: set) -> dict:
    """Map the drawn URDF links to local ``tools/meshes/<arm>/<stem>.stl`` files, if present.

    The stem is the link's mesh file name; a link with no mesh element uses
    ``<link name>.stl``. Links not drawn are skipped (they would not move).
    """
    import xml.etree.ElementTree as ET

    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        if link.get("name") not in drawn:
            continue
        for kind in ("visual", "collision"):
            node = link.find(kind)
            mesh = node.find("geometry/mesh") if node is not None else None
            if mesh is None:
                continue
            stl = _MESH_ROOT / name / (Path(mesh.get("filename")).stem + ".stl")
            if not stl.is_file() or mesh.get("scale") not in (None, "1 1 1"):
                continue
            org = node.find("origin")
            xyz = gd._parse_triple(org.get("xyz") if org is not None else None, (0, 0, 0))
            rpy = gd._parse_triple(org.get("rpy") if org is not None else None, (0, 0, 0))
            out[link.get("name")] = (stl, xyz, rpy)
            break
        else:
            if link.find("visual/geometry/mesh") is None and link.find("collision/geometry/mesh") is None:
                stl = _MESH_ROOT / name / f"{link.get('name')}.stl"
                if stl.is_file():
                    out[link.get("name")] = (stl, (0, 0, 0), (0, 0, 0))
    return out


def _find_urdf(name: str) -> Path:
    found = sorted(u for u in _REPOS.glob(f"*/rust/src/**/{name}.urdf") if "codegen" not in u.parts)
    if not found:
        known = sorted({u.stem for u in _REPOS.glob("*/rust/src/**/*.urdf") if "codegen" not in u.parts})
        raise SystemExit(f"no URDF for arm {name!r}; known: {', '.join(known)}")
    return found[0]


def _find_plugin(oem_dir: Path, name: str) -> Path:
    """The newest built plugin library of `name` (``*_<name>.<ext>``) in `oem_dir`/target."""
    found = [p for profile in ("release", "debug")
             for p in (oem_dir / "target" / profile).glob(f"*_{name}{_PLUGIN_EXT}")]
    if not found:
        raise SystemExit(
            f"no built plugin for {name!r} under {oem_dir / 'target'}; build it first "
            f"(cargo build --release in {oem_dir}) or pass --plugin"
        )
    return max(found, key=lambda p: p.stat().st_mtime)


def load_arm(name: str, plugin: Optional[Path] = None, config: str = "") -> Arm:
    urdf = _find_urdf(name)
    oem_dir = _REPOS / urdf.relative_to(_REPOS).parts[0]
    plugin = Path(plugin) if plugin else _find_plugin(oem_dir, name)
    base, ee = _read_endpoints(urdf.parent)
    joints = gd.parse_urdf_joints(urdf)
    chain = gd.order_urdf_chain(joints, base, ee)
    declared = _joint_limits(urdf)
    limits = [declared.get(jt.name, (-np.pi, np.pi)) for jt in chain if jt.actuated]
    try:
        plugin_math = importlib.import_module("dexforge_plugin").PluginMath
    except (ImportError, AttributeError):
        raise SystemExit("cannot import dexforge_plugin.PluginMath; build tools/plugin_bindings first (see its README)")
    try:
        math = plugin_math(str(plugin), config)
    except RuntimeError as e:
        raise SystemExit(f"cannot load the plugin: {e}")
    if math.dof != len(limits):
        raise SystemExit(f"{plugin.name} has {math.dof} DOF but {urdf.name} has {len(limits)} actuated joints")
    attached = _attached_links(joints, {chain[0].parent, *(jt.child for jt in chain)}, declared)
    drawn = {chain[0].parent, *(jt.child for jt in chain), *(link for link, _, _ in attached)}
    return Arm(name, chain, limits, math, plugin, chain[0].parent, _link_meshes(urdf, name, drawn), attached)


def _attached_links(joints, chain_links: set, limits: dict) -> list:
    """The links hanging off `chain_links` (e.g. a gripper past the last one), parents first,
    as ``(link, parent, parent-to-link transform)`` with each joint at 0 clamped into its limits."""
    out, have = [], set(chain_links)
    grown = True
    while grown:
        grown = False
        for jt in joints:
            if jt.parent in have and jt.child not in have:
                lo, hi = limits.get(jt.name, (0.0, 0.0))
                out.append((jt.child, jt.parent, _joint_tf(jt, min(max(0.0, lo), hi))))
                have.add(jt.child)
                grown = True
    return out


# --------------------------------------------------------------------------- #
# URDF chain kinematics
# --------------------------------------------------------------------------- #
def _rpy_to_rot(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp_, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp_], [0, 1, 0], [-sp_, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def urdf_fk(arm: Arm, q: np.ndarray) -> np.ndarray:
    """Forward kinematics of the URDF chain in the URDF base frame."""
    t = np.eye(4)
    qi = 0
    for jt in arm.chain:
        o = np.eye(4)
        o[:3, :3] = _rpy_to_rot(jt.origin_rpy)
        o[:3, 3] = jt.origin_xyz
        t = t @ o
        if jt.actuated:
            ax = np.asarray(gd._normalize_axis(jt.axis, jt.name))
            m = np.eye(4)
            if jt.jtype == "prismatic":
                m[:3, 3] = ax * q[qi]
            else:
                k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                m[:3, :3] = np.eye(3) + np.sin(q[qi]) * k + (1 - np.cos(q[qi])) * (k @ k)
            t = t @ m
            qi += 1
    return t


def _rotvec_axis(r: np.ndarray) -> np.ndarray:
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(w)
    return w / n if n > 1e-9 else np.zeros(3)


def solver_frame_offsets(arm: Arm, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Fit constant ``M`` (base) and ``N`` (tool) with ``fk_solver = M @ fk_urdf @ N``.

    The driver model can use a base/tool frame that differs from the raw URDF
    (e.g. UR5's base is rotated 180 degrees about Z); a TCP offset folds into
    ``N``. Exits if no constant ``M``/``N`` explains the model, i.e. the URDF and
    driver are inconsistent (or a calibration has changed the geometry).
    """
    qs = [sample_q(arm, rng) for _ in range(24)]
    fs = [np.asarray(arm.fk(q.tolist())) for q in qs]
    fu = [urdf_fk(arm, q) for q in qs]
    src, dst = [], []
    for i in range(1, len(qs)):
        a = _rotvec_axis(fu[i][:3, :3] @ fu[0][:3, :3].T)
        b = _rotvec_axis(fs[i][:3, :3] @ fs[0][:3, :3].T)
        if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
            src.append(a)
            dst.append(b)
    u, _, vt = np.linalg.svd(np.array(dst).T @ np.array(src))
    r_m = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    r_n = fu[0][:3, :3].T @ r_m.T @ fs[0][:3, :3]
    rows, rhs = [], []
    for f_s, f_u in zip(fs, fu):
        rows.append(np.hstack([r_m @ f_u[:3, :3], np.eye(3)]))
        rhs.append(f_s[:3, 3] - r_m @ f_u[:3, 3])
    sol, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r_m, sol[3:]
    n = np.eye(4)
    n[:3, :3], n[:3, 3] = r_n, sol[:3]
    err = max(np.abs(m @ f_u @ n - f_s).max() for f_s, f_u in zip(fs, fu))
    if err > 1e-6:
        raise SystemExit(
            f"plugin FK is not a constant base/tool-frame transform of the URDF chain "
            f"(max residual {err:.2e}); the URDF and driver are inconsistent, or a calibration "
            f"changed the geometry."
        )
    return m, n


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rpy_to_rot(rpy)
    t[:3, 3] = xyz
    return t


def rot_to_wxyz(r: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(w, x, y, z)`` of a rotation matrix."""
    m = np.asarray(r, dtype=float)
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def wxyz_to_rot(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_to_tf(position, wxyz) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = wxyz_to_rot(wxyz)
    t[:3, 3] = position
    return t


def link_frames(arm: Arm, offset: np.ndarray, q: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """World transform of each chain joint's child link (after the joint), in chain order."""
    t = offset.copy()
    out = []
    qi = 0
    for jt in arm.chain:
        t = t @ _joint_tf(jt, q[qi] if jt.actuated else 0.0)
        qi += jt.actuated
        out.append((jt.child, t.copy()))
    return out


def _joint_tf(jt, value: float) -> np.ndarray:
    """Parent-to-child transform of URDF joint `jt` at position `value` (ignored if not actuated)."""
    t = _tf(jt.origin_xyz, jt.origin_rpy)
    if jt.actuated:
        ax = np.asarray(gd._normalize_axis(jt.axis, jt.name))
        m = np.eye(4)
        if jt.jtype == "prismatic":
            m[:3, 3] = ax * value
        else:
            k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            m[:3, :3] = np.eye(3) + np.sin(value) * k + (1 - np.cos(value)) * (k @ k)
        t = t @ m
    return t


def read_stl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a binary STL file (vertices are not merged)."""
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    if len(raw) != 84 + 50 * n:
        raise ValueError(f"{path} is not a binary STL file")
    rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    tris = np.frombuffer(raw, dtype=rec, count=n, offset=84)["v"]
    return tris.reshape(-1, 3).astype(np.float64), np.arange(3 * n, dtype=np.uint32).reshape(n, 3)


# --------------------------------------------------------------------------- #
# IK helpers and checks
# --------------------------------------------------------------------------- #
def sample_q(arm: Arm, rng: np.random.Generator) -> np.ndarray:
    lo = np.array([l for l, _ in arm.limits])
    hi = np.array([h for _, h in arm.limits])
    return rng.uniform(lo, hi)


def _pose7(tf: np.ndarray) -> List[float]:
    w, x, y, z = rot_to_wxyz(tf[:3, :3])
    return [*map(float, tf[:3, 3]), float(x), float(y), float(z), float(w)]


def _ik_all(arm: Arm, tf: np.ndarray, seed: Optional[np.ndarray]) -> List[np.ndarray]:
    """Every solution from the plugin's ``ik_all`` (the kernel's IK query): with a
    seed, least joint travel first, each joint on the seed's 2pi turn when the limits allow."""
    return [np.asarray(s) for s in arm.math.ik_all(_pose7(tf), None if seed is None else seed.tolist())]


def _pose_error(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    pos = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return pos, float(np.arccos(np.clip(c, -1.0, 1.0)))


def why_no_ik(arm: Arm, tf: np.ndarray, q0: Optional[np.ndarray]) -> str:
    """Why `tf` has no IK solution within the limits: the joints that the solution nearest `q0`
    ignoring the limits (damped least squares on the plugin FK) puts outside them, or how far
    out of reach `tf` is."""
    def resid(q):
        f = arm.fk(q)
        r = f[:3, :3].T @ tf[:3, :3]
        ang = np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
        return np.r_[tf[:3, 3] - f[:3, 3], 0.1 * ang * _rotvec_axis(r)]  # 0.1 m per rad

    q = np.zeros(arm.dof) if q0 is None else np.array(q0, dtype=float)
    for _ in range(200):
        r = resid(q)
        if r @ r < 1e-18:
            break
        jac = np.stack([(resid(q + e) - r) / 1e-7 for e in 1e-7 * np.eye(arm.dof)], axis=1)
        dq = -jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), r)
        q += dq * min(1.0, 0.3 / max(np.linalg.norm(dq), 1e-12))
    pos, ang = _pose_error(arm.fk(q), tf)
    if pos > 1e-6 or ang > 1e-5:
        return f"out of reach (the closest pose is {pos * 1e3:.0f} mm, {np.degrees(ang):.0f} deg off)"
    bad = []
    for j, (lo, hi) in enumerate(arm.limits):
        q[j] += 2 * np.pi * np.round(((lo + hi) / 2 - q[j]) / (2 * np.pi))
        if not lo - 1e-9 <= q[j] <= hi + 1e-9:
            bad.append(f"j{j + 1} {q[j]:+.2f} (limits {lo:+.2f}..{hi:+.2f})")
    if not bad:
        return f"IK solver miss: q = {np.array2string(q, precision=3)} reaches it within the limits"
    return "outside the joint limits: the nearest solution needs " + ", ".join(bad)


def tool_tf(arm: Arm, offset: np.ndarray, tool: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The URDF chain's tool frame in the solver's base frame."""
    return offset @ urdf_fk(arm, q) @ tool


def check_fk(arm: Arm, offset: np.ndarray, tool: np.ndarray, rng: np.random.Generator, n: int = 20) -> float:
    worst = 0.0
    for _ in range(n):
        q = sample_q(arm, rng)
        pos, ang = _pose_error(tool_tf(arm, offset, tool, q), arm.fk(q))
        worst = max(worst, pos, ang)
    return worst


# --------------------------------------------------------------------------- #
# Interactive viewer
# --------------------------------------------------------------------------- #
class Viewer:
    """The arm, its tool frame and a draggable IK target in a viser scene."""

    def __init__(self, server, arm: Arm, offset: np.ndarray, tool: np.ndarray, use_meshes: bool,
                 jump_threshold: float = 0.2) -> None:
        self.server = server
        self.arm = arm
        self.offset = offset
        self.tool = tool
        self.jump_threshold = jump_threshold
        self.jumps = 0
        self._cause = "initial target"
        self._unreachable = False
        self.meshes = arm.meshes if use_meshes else {}
        scene = server.scene
        scene.add_grid("/grid", width=2.0, height=2.0, cell_size=0.1, section_size=0.5)
        scene.add_frame("/base", axes_length=0.12, axes_radius=0.004,
                        wxyz=rot_to_wxyz(offset[:3, :3]), position=offset[:3, 3])
        self._mesh_nodes = {}
        for i, (link, (stl, xyz, rpy)) in enumerate(self.meshes.items()):
            verts, faces = read_stl(stl)
            color = (115, 115, 128) if link == arm.base_link else _PALETTE[i % 2]
            self._mesh_nodes[link] = (scene.add_mesh_simple(f"/arm/{link}", verts, faces, color=color, side="double"),
                                      _tf(xyz, rpy))
        if arm.base_link in self._mesh_nodes:
            node, local = self._mesh_nodes[arm.base_link]
            self._place(node, offset @ local)
        self._joint_nodes = []
        if not self.meshes:
            self._joint_nodes = [scene.add_icosphere(f"/arm/joint{i}", radius=_JOINT_RADIUS, color=(230, 128, 25))
                                 for i in range(arm.dof)]
        self._tool_node = scene.add_frame("/tool", axes_length=_AXIS_LEN, axes_radius=0.004)
        self.target = scene.add_transform_controls("/target", scale=0.2)
        scene.add_icosphere("/target/marker", radius=0.018, color=(255, 50, 205))

        gui = server.gui
        self._status = gui.add_markdown("")
        prev_btn = gui.add_button("Previous solution")
        next_btn = gui.add_button("Next solution")
        rand_btn = gui.add_button("Random target")
        prev_btn.on_click(lambda _: self.select(-1))
        next_btn.on_click(lambda _: self.select(+1))
        rand_btn.on_click(lambda _: self.random_target())
        self.target.on_update(lambda _: self.resolve())

        self.rng = np.random.default_rng()
        self.sols: List[np.ndarray] = []
        self.idx = 0
        self.q: Optional[np.ndarray] = None

    @staticmethod
    def _place(node, t: np.ndarray) -> None:
        node.wxyz = rot_to_wxyz(t[:3, :3])
        node.position = t[:3, 3]

    def target_tf(self) -> np.ndarray:
        return pose_to_tf(self.target.position, self.target.wxyz)

    def set_target(self, tf: np.ndarray) -> None:
        self._place(self.target, tf)
        self.resolve()

    def random_target(self) -> None:
        self._cause = "random target"
        self.set_target(self.arm.fk(sample_q(self.arm, self.rng)))

    def resolve(self) -> None:
        # Seeded with the configuration on screen, so dragging the target
        # follows one branch instead of jumping between them.
        self.sols = _ik_all(self.arm, self.target_tf(), self.q)
        self.idx = 0
        self.show()

    def select(self, step: int) -> None:
        if self.sols:
            self._cause = "next solution" if step > 0 else "previous solution"
            self.idx = (self.idx + step) % len(self.sols)
            self.show()

    def _log_jump(self, q: np.ndarray) -> None:
        """Print a change of the shown configuration in which a joint moves more than `jump_threshold`."""
        cause, self._cause = self._cause, "drag"
        if self.q is None:
            return
        delta = q - self.q
        big = np.flatnonzero(np.abs(delta) > self.jump_threshold)
        if big.size == 0:
            return
        self.jumps += 1
        joints = ", ".join(f"j{i + 1} {delta[i]:+.3f}" for i in big)
        what = (f"nearest of {len(self.sols)} solutions" if cause == "drag"
                else f"showing solution {self.idx + 1}/{len(self.sols)}")
        print(f"IK JUMP #{self.jumps} ({cause}; {what}): max |dq| {np.max(np.abs(delta)):.3f} rad [{joints}]\n"
              f"  from q = {np.array2string(self.q, precision=3, suppress_small=True)}\n"
              f"  to   q = {np.array2string(q, precision=3, suppress_small=True)}", flush=True)

    def show(self) -> None:
        if not self.sols:
            why = why_no_ik(self.arm, self.target_tf(), self.q)
            self._status.content = f"**IK: no solution**, {why}; showing the last solution"
            if not self._unreachable:
                print(f"IK: no solution, {why} (further misses are not logged until IK succeeds again)",
                      flush=True)
            self._unreachable = True
            return
        if self._unreachable:
            print("IK: solutions again", flush=True)
            self._unreachable = False
        q = self.sols[self.idx]
        self._log_jump(q)
        self.q = q
        self.draw(q)
        pos, ang = _pose_error(tool_tf(self.arm, self.offset, self.tool, q), self.target_tf())
        qs = np.array2string(q, precision=3, suppress_small=True)
        self._status.content = (
            f"**Solution {self.idx + 1}/{len(self.sols)}**  \n"
            f"pos err {pos:.2e} m, rot err {ang:.2e} rad  \nq = {qs}"
        )
        print(f"solution {self.idx + 1}/{len(self.sols)}  pos err {pos:.2e} m  rot err {ang:.2e} rad  q = {qs}",
              flush=True)

    def draw(self, q: np.ndarray) -> None:
        frames = link_frames(self.arm, self.offset, q)
        world = dict(frames)
        for link, parent, local in self.arm.attached:
            world[link] = world.get(parent, self.offset) @ local
        for link, t in world.items():
            if link in self._mesh_nodes:
                node, local = self._mesh_nodes[link]
                self._place(node, t @ local)
        if not self.meshes:
            joints = [t for (_, t), jt in zip(frames, self.arm.chain) if jt.actuated]
            for node, t in zip(self._joint_nodes, joints):
                node.position = t[:3, 3]
            pts = np.array([self.offset[:3, 3]] + [t[:3, 3] for _, t in frames])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            self.server.scene.add_line_segments("/arm/links", segs, colors=_PALETTE[1], thickness=2 * _LINK_RADIUS)
        self._place(self._tool_node, frames[-1][1] @ self.tool)


def run_viewer(arm: Arm, offset: np.ndarray, tool: np.ndarray, target: np.ndarray,
               use_meshes: bool, host: str, port: int, jump_threshold: float = 0.2) -> None:
    import viser

    server = viser.ViserServer(host=host, port=port)
    viewer = Viewer(server, arm, offset, tool, use_meshes, jump_threshold)
    viewer.set_target(target)
    print(f"viewer at http://localhost:{port} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm", default="ur5", help="arm name, e.g. ur5 (default), franka_panda, so101")
    ap.add_argument("--plugin", type=Path, help="driver plugin library (default: newest build under repos/<oem>/target)")
    ap.add_argument("--config", default="", help="plugin config blob, as the kernel's [arm] params (e.g. model=<file>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--capsules", action="store_true", help="draw lines and spheres even if meshes exist")
    ap.add_argument("--check", action="store_true", help="print the checks and exit without a viewer")
    ap.add_argument("--host", default="127.0.0.1", help="viser server host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="viser server port (default 8080)")
    ap.add_argument("--jump-threshold", type=float, default=0.2,
                    help="log an IK jump when a joint moves more than this (rad) between shown solutions (default 0.2)")
    args = ap.parse_args(argv)

    arm = load_arm(args.arm, args.plugin, args.config)
    print(f"[{arm.name}] plugin {arm.plugin}" + (" (calibrated)" if arm.math.is_calibrated else ""))
    rng = np.random.default_rng(args.seed)
    offset, tool = solver_frame_offsets(arm, rng)

    worst = check_fk(arm, offset, tool, rng)
    status = "OK" if worst < _FK_TOL else "MISMATCH"
    print(f"[{arm.name}] {arm.dof} DOF; URDF chain vs plugin FK worst error {worst:.2e} ({status})")
    if worst >= _FK_TOL:
        return 1

    q_true = sample_q(arm, rng)
    target = arm.fk(q_true)
    sols = _ik_all(arm, target, None)
    print(f"[{arm.name}] {len(sols)} IK solution(s) for the random target")
    worst_ik = 0.0
    for i, q in enumerate(sols):
        pos, ang = _pose_error(tool_tf(arm, offset, tool, q), target)
        worst_ik = max(worst_ik, pos, ang)
        print(f"  #{i + 1}: pos err {pos:.2e} m, rot err {ang:.2e} rad")
    seed = sample_q(arm, rng)
    seeded = _ik_all(arm, target, seed)
    travel = [float(np.linalg.norm(q - seed)) for q in seeded]
    order_ok = len(seeded) == len(sols) and travel == sorted(travel)
    print(f"[{arm.name}] seeded ik_all: {len(seeded)} solution(s), joint-travel order {'OK' if order_ok else 'BROKEN'}")
    near_seed = q_true + rng.uniform(-0.05, 0.05, arm.dof)
    # A redundant arm holds its lock joint at the seed, so `near` need not be `q_true`:
    # require that it reaches the target with a small step from the seed.
    near = arm.math.ik_one(_pose7(target), near_seed.tolist(), "near")
    near_ok = near is not None
    why = "no solution"
    if near_ok:
        near = np.asarray(near)
        pos, ang = _pose_error(tool_tf(arm, offset, tool, near), target)
        step = float(np.max(np.abs(near - near_seed)))
        near_ok = max(pos, ang) < _FK_TOL and step < 0.2
        why = f"pos err {pos:.1e} m, rot err {ang:.1e} rad, largest joint step {step:.3f} rad"
    print(f"[{arm.name}] ik_one(near) from a nearby seed "
          f"{'reaches the target close to the seed' if near_ok else 'FAILED: ' + why}")

    if args.check:
        return 0 if sols and order_ok and near_ok and worst_ik < _FK_TOL else 1
    run_viewer(arm, offset, tool, target, not args.capsules, args.host, args.port, args.jump_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())