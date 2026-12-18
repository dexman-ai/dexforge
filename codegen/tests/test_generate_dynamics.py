"""Numerical validation of the symbolic dynamics in ``codegen/generate_dynamics.py``.

Builds a synthetic planar RR (2-DOF, revolute-about-z) artifact plus a matching
URDF carrying ``<inertial>`` blocks, derives the symbolic dynamics and checks it
against an independent closed-form model:

* ``gravity`` equals the finite-difference gradient of the potential energy,
* ``mass_matrix`` equals the energy-method mass matrix built from numeric
  Jacobians (and is symmetric),
* ``coriolis`` (recursive Newton-Euler) equals the Christoffel-symbol expansion
  of the mass matrix, an independent derivation kept here as the reference,
  and satisfies the passivity identity ``qd^T Mdot qd == 2 qd^T (C qd)``.

A second, spatial 3-DOF chain (skewed joint frames, full inertia tensors, a
composite link and a link whose only mass hangs off a fixed joint) checks the
same Coriolis identity where the planar arm cannot, and evaluates the emitted
Rust text itself.

These run offline only (SymPy is not a CI dependency); the test skips cleanly
when SymPy / NumPy are unavailable.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sympy")
import sympy as sp  # noqa: E402  (after importorskip)

_CODEGEN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODEGEN))
import generate_dynamics as G  # noqa: E402

# Planar RR geometry shared between the generator fixtures and the reference.
L1, LC1, M1, IZ1 = 0.5, 0.25, 2.0, 0.03
L2, LC2, M2, IZ2 = 0.4, 0.2, 1.5, 0.007
GRAVITY = (0.0, -9.81, 0.0)


def _write_fixtures(tmp_path: Path):
    artifact = tmp_path / "synth_ik.py"
    artifact.write_text(
        "import numpy as np\n"
        'BASE_LINK = "base"\n'
        'EE_LINK = "l2"\n'
        "DOF = 2\n"
        "def _tx(d):\n"
        "    m = np.eye(4); m[0, 3] = d; return m\n"
        "_JOINT_AXES = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])]\n"
        "_JOINT_T_LEFTS = [np.eye(4), np.eye(4)]\n"
        f"_JOINT_T_RIGHTS = [_tx({L1}), _tx({L2})]\n"
    )
    urdf = tmp_path / "synth.urdf"
    urdf.write_text(
        f"""<robot name="rr">
  <link name="base"/>
  <link name="l1">
    <inertial>
      <origin xyz="{LC1} 0 0" rpy="0 0 0"/>
      <mass value="{M1}"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="{IZ1}"/>
    </inertial>
  </link>
  <link name="l2">
    <inertial>
      <origin xyz="{LC2} 0 0" rpy="0 0 0"/>
      <mass value="{M2}"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.006" iyz="0" izz="{IZ2}"/>
    </inertial>
  </link>
  <link name="tool"/>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="{L1} 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="tool_mount" type="fixed">
    <parent link="l2"/><child link="tool"/>
    <origin xyz="0.1 0 0" rpy="0 0 0"/>
  </joint>
</robot>
"""
    )
    return artifact, urdf


def test_order_urdf_chain_accepts_side_branches_when_endpoints_are_known():
    joints = [
        G.UrdfJoint(name="j0", jtype="revolute", parent="base", child="l1", axis=(0.0, 0.0, 1.0)),
        G.UrdfJoint(name="j1", jtype="revolute", parent="l1", child="l2", axis=(0.0, 0.0, 1.0)),
        G.UrdfJoint(name="tool_mount", jtype="fixed", parent="l2", child="tool", axis=(0.0, 0.0, 1.0)),
        G.UrdfJoint(name="camera_mount", jtype="fixed", parent="base", child="camera", axis=(0.0, 0.0, 1.0)),
    ]

    chain = G.order_urdf_chain(joints, base_link=None, ee_link="tool")

    assert [joint.name for joint in chain] == ["j0", "j1", "tool_mount"]


def test_order_urdf_chain_handles_helper_branch_off_base_link():
    joints = [
        G.UrdfJoint(name="shoulder_pan_joint", jtype="revolute", parent="base_link", child="shoulder_link", axis=(0.0, 0.0, 1.0)),
        G.UrdfJoint(name="base_link-base_fixed_joint", jtype="fixed", parent="base_link", child="base", axis=(1.0, 0.0, 0.0)),
        G.UrdfJoint(name="shoulder_lift_joint", jtype="revolute", parent="shoulder_link", child="upper_arm_link", axis=(0.0, 1.0, 0.0)),
        G.UrdfJoint(name="tool_mount", jtype="fixed", parent="upper_arm_link", child="tool0", axis=(1.0, 0.0, 0.0)),
    ]

    chain = G.order_urdf_chain(joints, base_link="base_link", ee_link="tool0")

    assert [joint.name for joint in chain] == [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "tool_mount",
    ]


def _com_positions(q):
    q0, q1 = q
    p1 = np.array([LC1 * np.cos(q0), LC1 * np.sin(q0), 0.0])
    p2 = np.array(
        [
            L1 * np.cos(q0) + LC2 * np.cos(q0 + q1),
            L1 * np.sin(q0) + LC2 * np.sin(q0 + q1),
            0.0,
        ]
    )
    return p1, p2


def _potential(q):
    # U = -sum_i m_i (g . p_i); g = (0, -9.81, 0)  ->  U = 9.81 * sum m_i p_iy
    p1, p2 = _com_positions(q)
    return 9.81 * (M1 * p1[1] + M2 * p2[1])


def _gravity_ref(q):
    eps = 1e-6
    out = np.zeros(2)
    for i in range(2):
        a, b = q.copy(), q.copy()
        a[i] += eps
        b[i] -= eps
        out[i] = (_potential(a) - _potential(b)) / (2 * eps)
    return out


def _mass_ref(q):
    eps = 1e-6
    jv = [np.zeros((3, 2)), np.zeros((3, 2))]
    for body in range(2):
        for j in range(2):
            a, b = q.copy(), q.copy()
            a[j] += eps
            b[j] -= eps
            jv[body][:, j] = (_com_positions(a)[body] - _com_positions(b)[body]) / (2 * eps)
    jw = [
        np.array([[0, 0], [0, 0], [1, 0]], float),
        np.array([[0, 0], [0, 0], [1, 1]], float),
    ]
    iz, mass = [IZ1, IZ2], [M1, M2]
    m = np.zeros((2, 2))
    for body in range(2):
        i_world = np.diag([0.0, 0.0, iz[body]])
        m += mass[body] * jv[body].T @ jv[body] + jw[body].T @ i_world @ jw[body]
    return m


def _christoffel_coriolis(mass_matrix, q_syms, qd_syms):
    """``C(q, qd) qd`` from the Christoffel symbols of the first kind of ``M``.

    The textbook derivation, independent of the generator's recursive
    Newton-Euler pass. Its size grows with the cube of the joint count, which
    is why the generator does not emit it; it is fine for these small chains.
    """
    n = len(q_syms)
    tau = sp.zeros(n, 1)
    for i in range(n):
        acc = sp.Integer(0)
        for j in range(n):
            for k in range(n):
                c_ijk = sp.Rational(1, 2) * (
                    sp.diff(mass_matrix[i, j], q_syms[k])
                    + sp.diff(mass_matrix[i, k], q_syms[j])
                    - sp.diff(mass_matrix[j, k], q_syms[i])
                )
                acc += c_ijk * qd_syms[k] * qd_syms[j]
        tau[i] = acc
    return tau


def test_dynamics_matches_planar_rr_reference(tmp_path):
    artifact, urdf = _write_fixtures(tmp_path)
    mod = G.load_artifact(str(artifact))
    t_lefts, axes, t_rights, _ = G.extract_chain(mod)
    _, q_syms, frames = G.build_fk(t_lefts, axes, t_rights)
    dyn = G.build_dynamics(
        axes,
        frames,
        t_rights,
        q_syms,
        urdf,
        *G.extract_base_ee_links(mod),
    )

    grav_f = sp.lambdify(q_syms + dyn.gravity_syms, dyn.gravity, "numpy")
    mass_f = sp.lambdify(q_syms, dyn.mass_matrix, "numpy")
    cor_f = sp.lambdify(q_syms + dyn.qd_syms, dyn.coriolis.closed_form(), "numpy")
    cor_ref_f = sp.lambdify(
        q_syms + dyn.qd_syms,
        _christoffel_coriolis(dyn.mass_matrix, q_syms, dyn.qd_syms),
        "numpy",
    )

    rng = np.random.default_rng(0)
    for _ in range(64):
        q = rng.uniform(-np.pi, np.pi, 2)
        qd = rng.uniform(-2.0, 2.0, 2)

        g_sym = np.asarray(grav_f(*q, *GRAVITY), float).reshape(-1)
        assert np.allclose(g_sym, _gravity_ref(q), atol=1e-6)

        m_sym = np.asarray(mass_f(*q), float)
        assert np.allclose(m_sym, m_sym.T, atol=1e-12)  # symmetric
        assert np.allclose(m_sym, _mass_ref(q), atol=1e-6)

        c_sym = np.asarray(cor_f(*q, *qd), float).reshape(-1)
        c_ref = np.asarray(cor_ref_f(*q, *qd), float).reshape(-1)
        assert np.allclose(c_sym, c_ref, atol=1e-12)

        # Passivity: qd^T Mdot qd == 2 qd^T (C qd).
        eps = 1e-6
        m_dot = np.zeros((2, 2))
        for k in range(2):
            a, b = q.copy(), q.copy()
            a[k] += eps
            b[k] -= eps
            m_dot += (
                (np.asarray(mass_f(*a), float) - np.asarray(mass_f(*b), float))
                / (2 * eps)
                * qd[k]
            )
        assert abs(qd @ (m_dot @ qd) - 2 * qd @ c_sym) < 1e-6


def _spatial_fixture(tmp_path: Path):
    """A 3-DOF spatial chain and its dynamics.

    Joint axes along z, y and x with skewed joint frames; link ``l2`` and its
    fixed child ``l2b`` both carry mass (one composite body); ``l3`` is massless
    and its only mass is the fixed child ``tool``. The kinematic chain handed to
    the generator is the URDF's own, so the base-alignment rotation is the identity.
    """
    urdf = tmp_path / "spatial.urdf"
    urdf.write_text(
        """<robot name="spatial">
  <link name="base"/>
  <link name="l1">
    <inertial>
      <origin xyz="0.02 -0.01 0.05" rpy="0.3 -0.2 0.5"/>
      <mass value="1.7"/>
      <inertia ixx="0.012" ixy="0.001" ixz="-0.002" iyy="0.015" iyz="0.0005" izz="0.009"/>
    </inertial>
  </link>
  <link name="l2">
    <inertial>
      <origin xyz="0.06 0.01 -0.02" rpy="0 0.4 0"/>
      <mass value="1.1"/>
      <inertia ixx="0.004" ixy="-0.0003" ixz="0.0002" iyy="0.007" iyz="0.0001" izz="0.006"/>
    </inertial>
  </link>
  <link name="l2b">
    <inertial>
      <origin xyz="-0.01 0.03 0.04" rpy="0.2 0 -0.6"/>
      <mass value="0.6"/>
      <inertia ixx="0.002" ixy="0.0001" ixz="0" iyy="0.0015" iyz="-0.0002" izz="0.0025"/>
    </inertial>
  </link>
  <link name="l3"/>
  <link name="tool">
    <inertial>
      <origin xyz="0 0.01 0.03" rpy="0 0 0"/>
      <mass value="0.4"/>
      <inertia ixx="0.0008" ixy="0" ixz="0.0001" iyy="0.0009" iyz="0" izz="0.0004"/>
    </inertial>
  </link>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0.05 0 0.12" rpy="1.5707963267948966 0 0.4"/><axis xyz="0 1 0"/>
  </joint>
  <joint name="l2_to_l2b" type="fixed">
    <parent link="l2"/><child link="l2b"/>
    <origin xyz="0.1 0.02 0" rpy="0 0.3 0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l2b"/><child link="l3"/>
    <origin xyz="0 -0.03 0.2" rpy="-0.7 0.2 0"/><axis xyz="1 0 0"/>
  </joint>
  <joint name="tool_mount" type="fixed">
    <parent link="l3"/><child link="tool"/>
    <origin xyz="0.01 0.02 0.08" rpy="0.1 0 0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    chain = G.order_urdf_chain(G.parse_urdf_joints(urdf), "base", "tool")
    t_lefts, axes, t_rights = [], [], []
    pending = sp.eye(4)
    for jt in chain:
        pending = pending * G._urdf_origin_transform(jt)
        if jt.actuated:
            t_lefts.append(pending)
            axes.append(sp.Matrix(G._normalize_axis(jt.axis, jt.name)))
            t_rights.append(sp.eye(4))
            pending = sp.eye(4)
    t_rights[-1] = pending
    t_ee, q_syms, frames = G.build_fk(t_lefts, axes, t_rights)
    dyn = G.build_dynamics(axes, frames, t_rights, q_syms, urdf, "base", "tool")
    return chain, t_ee, G.build_jacobian(t_ee, axes, frames), q_syms, dyn


def test_links_fold_fixed_joints_and_merge_their_inertials(tmp_path):
    chain, *_ = _spatial_fixture(tmp_path)
    links = G.build_links(chain)
    assert len(links) == 3
    assert [float(lk.mass) for lk in links] == pytest.approx([1.7, 1.1 + 0.6, 0.4])
    # The massless `l3` carries the tool: its centre of mass is the tool's, in l3's frame.
    tool = G._urdf_origin_transform(chain[-1]) * sp.Matrix([0, 0.01, 0.03, 1])
    assert np.allclose(np.array(links[2].com, float).ravel(), np.array(tool[:3, 0], float).ravel(), atol=1e-12)
    # j2 sits behind the fixed joint, so its parent transform includes that joint's origin.
    assert not np.allclose(np.array(links[2].p_parent, float).ravel(), [0.0, -0.03, 0.2])


def test_coriolis_matches_christoffel_on_a_spatial_chain(tmp_path):
    _, _, _, q_syms, dyn = _spatial_fixture(tmp_path)
    args = q_syms + dyn.qd_syms
    cor_f = sp.lambdify(args, dyn.coriolis.closed_form(), "numpy")
    ref_f = sp.lambdify(args, _christoffel_coriolis(dyn.mass_matrix, q_syms, dyn.qd_syms), "numpy")
    rng = np.random.default_rng(1)
    for _ in range(64):
        q = rng.uniform(-np.pi, np.pi, 3)
        qd = rng.uniform(-3.0, 3.0, 3)
        got = np.asarray(cor_f(*q, *qd), float).reshape(-1)
        want = np.asarray(ref_f(*q, *qd), float).reshape(-1)
        assert np.allclose(got, want, atol=1e-12), (got, want)
    # The first joint turns the whole arm about a fixed axis: its angle cannot matter.
    assert q_syms[0] not in dyn.coriolis.closed_form().free_symbols


def test_emitted_coriolis_is_straight_line_and_evaluates_to_the_reference(tmp_path):
    _, t_ee, jac, q_syms, dyn = _spatial_fixture(tmp_path)
    rust = G.generate_rust("spatial", 3, t_ee, jac, q_syms, "generate_dynamics.py", dyn)
    body = re.search(r"^pub fn coriolis\(q: &\[f64; 3\], qd: &\[f64; 3\]\) -> \[f64; 3\] \{\n(.*?)^\}", rust, re.S | re.M)
    assert body, "coriolis is not emitted with the expected signature"
    lines = body.group(1).splitlines()
    assert all(re.match(r"    let \w+(: \[f64; 3\])? = .*;$", ln) for ln in lines[:-1]), "not a flat list of lets"
    assert lines[-1].strip() == "c"
    assert "libm::pow" not in body.group(1)

    # Run the Rust text: its expressions are also valid Python once `libm::` is `math.`.
    source = ["def coriolis(q, qd):"]
    for ln in lines[:-1]:
        name, expr = re.match(r"    let (\w+)(?:: \[f64; 3\])? = (.*);$", ln).groups()
        source.append(f"    {name} = {expr.replace('libm::', 'math.')}")
    source.append("    return c")
    scope = {"math": math}
    exec("\n".join(source), scope)

    ref_f = sp.lambdify(
        q_syms + dyn.qd_syms, _christoffel_coriolis(dyn.mass_matrix, q_syms, dyn.qd_syms), "numpy"
    )
    rng = np.random.default_rng(2)
    for _ in range(32):
        q = rng.uniform(-np.pi, np.pi, 3)
        qd = rng.uniform(-3.0, 3.0, 3)
        want = np.asarray(ref_f(*q, *qd), float).reshape(-1)
        assert np.allclose(scope["coriolis"](list(q), list(qd)), want, atol=1e-12)


def test_straight_line_shares_equal_lines_and_drops_unused_ones():
    a, b = sp.symbols("a b")
    prog = G.StraightLine()
    first = prog.bind(a * b)
    assert prog.bind(a * b) is first  # bound once
    assert prog.bind(a) is a and prog.bind(-b) == -b  # atoms are used in place
    prog.bind(a + b)  # never used
    total = prog.bind(first + 2)
    prog.finish([total, first])
    assert [str(sym) for sym, _ in prog.lines] == ["x0", "x1"]
    assert prog.closed_form() == sp.Matrix([a * b + 2, a * b])


def test_pinocchio_chain_xml_strips_world_transform_and_gripper_joints(tmp_path):
    import generate_dynamics_test_data as GD
    import xml.etree.ElementTree as ET

    urdf = tmp_path / "with_gripper.urdf"
    urdf.write_text(
        f"""<robot name="rr_gripper">
  <link name="world"/>
  <joint name="world_to_base" type="fixed">
    <parent link="world"/><child link="base"/>
    <origin xyz="0 0 1.0" rpy="1.5707963267948966 0 0"/>
  </joint>
  <link name="base"/>
  <link name="l1">
    <inertial>
      <origin xyz="{LC1} 0 0" rpy="0 0 0"/>
      <mass value="{M1}"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="{IZ1}"/>
    </inertial>
  </link>
  <link name="l2">
    <inertial>
      <origin xyz="{LC2} 0 0" rpy="0 0 0"/>
      <mass value="{M2}"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.006" iyz="0" izz="{IZ2}"/>
    </inertial>
  </link>
  <link name="finger">
    <inertial>
      <origin xyz="0.02 0 0" rpy="0 0 0"/>
      <mass value="0.2"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="{L1} 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="finger_joint" type="prismatic">
    <parent link="l2"/><child link="finger"/>
    <origin xyz="{L2} 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    xml_str = GD._build_chain_urdf_xml(urdf, base_link="base", ee_link="l2")
    root = ET.fromstring(xml_str)
    joint_names = [j.get("name") for j in root.findall("joint")]
    link_names = [l.get("name") for l in root.findall("link")]
    assert joint_names == ["j0", "j1"]
    assert link_names == ["base", "l1", "l2"]


def test_dataset_layout_and_gravity_arg_match_shared_rust_reader():
    import generate_dynamics_test_data as GD
    import numpy as np

    dof = 3
    case = (np.arange(dof), np.zeros(dof), np.zeros(dof), np.ones(dof), np.eye(dof), np.zeros(dof), np.ones(dof))
    blob = GD._pack_cases(dof, [case, case])
    # dexhal/conformance/datasets.rs: (6N + N²) little-endian f64 per case.
    assert len(blob) == 2 * (6 * dof + dof * dof) * 8
    assert GD.rust_gravity_arg((0.0, 0.0, -9.81)) == "&crate::datasets::DEFAULT_GRAVITY"
    assert GD.rust_gravity_arg((0, 0, -9.8)) == "&[0.0, 0.0, -9.8]"


def test_non_unit_urdf_axis_is_normalized_and_zero_axis_rejected(tmp_path):
    artifact, urdf = _write_fixtures(tmp_path)
    scaled_urdf = tmp_path / "scaled_axis.urdf"
    scaled_urdf.write_text(
        urdf.read_text(encoding="utf-8").replace('axis xyz="0 0 1"', 'axis xyz="0 0 2"'),
        encoding="utf-8",
    )
    mod = G.load_artifact(str(artifact))
    t_lefts, axes, t_rights, _ = G.extract_chain(mod)
    _, q_syms, frames = G.build_fk(t_lefts, axes, t_rights)
    dyn_unit = G.build_dynamics(axes, frames, t_rights, q_syms, urdf, "base", "l2")
    dyn_scaled = G.build_dynamics(axes, frames, t_rights, q_syms, scaled_urdf, "base", "l2")
    assert sp.simplify(dyn_unit.gravity - dyn_scaled.gravity) == sp.zeros(2, 1)
    assert sp.simplify(dyn_unit.mass_matrix - dyn_scaled.mass_matrix) == sp.zeros(2, 2)

    zero_urdf = tmp_path / "zero_axis.urdf"
    zero_urdf.write_text(
        urdf.read_text(encoding="utf-8").replace('axis xyz="0 0 1"', 'axis xyz="0 0 0"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zero"):
        G.build_dynamics(axes, frames, t_rights, q_syms, zero_urdf, "base", "l2")


def test_rotated_base_frame_aligns_horizontal_gravity_with_pinocchio(tmp_path):
    pytest.importorskip("pinocchio")
    import generate_dynamics_test_data as GD

    _, urdf = _write_fixtures(tmp_path)
    # Artifact uses a base frame rotated 180 deg about Z relative to the URDF:
    # at q=0, link 1 extends along -X in the artifact frame and +X in the URDF frame.
    artifact = tmp_path / "rot_rr_ik.py"
    artifact.write_text(
        "import numpy as np\n"
        'BASE_LINK = "base"\n'
        'EE_LINK = "l2"\n'
        "DOF = 2\n"
        "def _tx(d):\n"
        "    m = np.eye(4); m[0, 3] = d; return m\n"
        "_JOINT_AXES = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])]\n"
        f"_JOINT_T_LEFTS = [np.eye(4), _tx({-L1})]\n"
        f"_JOINT_T_RIGHTS = [np.eye(4), _tx({-L2})]\n",
        encoding="utf-8",
    )
    mod = G.load_artifact(str(artifact))
    t_lefts, axes, t_rights, _ = G.extract_chain(mod)
    _, q_syms, frames = G.build_fk(t_lefts, axes, t_rights)
    dyn = G.build_dynamics(axes, frames, t_rights, q_syms, urdf, "base", "l2")
    grav_f = sp.lambdify(q_syms + dyn.gravity_syms, dyn.gravity, "numpy")

    horiz_g = (3.5, -4.2, -9.81)
    dof, _, cases = GD.build_dataset(
        urdf,
        samples=8,
        seed=0,
        qd_limit=1.0,
        qdd_limit=2.0,
        gravity=horiz_g,
        base_link="base",
        ee_link="l2",
        arm="rot_rr",
        output_dir=tmp_path,
    )
    assert dof == 2
    for q, _qd, _qdd, g_pin, _m, _c, _tau in cases:
        g_sym = np.asarray(grav_f(*q, *horiz_g), dtype=float).reshape(-1)
        assert np.allclose(g_sym, g_pin, atol=1e-6)


def _base_alignment_for(angle: float):
    """R_base for a 3-joint chain whose ssik frame is the URDF frame rotated about Z."""
    c, s = np.cos(angle), np.sin(angle)
    r_true = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    axes_urdf = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])]
    positions = [np.zeros(3), np.array([0.0, 0.0, 0.3]), np.array([0.2, 0.1, 0.6])]
    axes = [sp.Matrix(r_true @ a) for a in axes_urdf]
    frames = [
        sp.Matrix(np.block([[np.eye(3), (r_true @ p)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
        for p in positions
    ]
    chain, prev = [], np.zeros(3)
    for i, (a, p) in enumerate(zip(axes_urdf, positions)):
        chain.append(
            G.UrdfJoint(
                name=f"j{i}", jtype="revolute", parent=f"l{i}", child=f"l{i + 1}",
                axis=tuple(a), origin_xyz=tuple(p - prev), origin_rpy=(0.0, 0.0, 0.0),
                child_inertial=None,
            )
        )
        prev = p
    return G.compute_base_alignment_rotation(axes, frames, chain), r_true


def test_base_alignment_snaps_float_noise_but_keeps_small_real_tilt():
    # Float noise and an exact 180 deg rotation snap to an exact integer matrix.
    for angle in (1e-12, np.pi):
        r_base, _ = _base_alignment_for(angle)
        assert np.array_equal(r_base, np.round(r_base))
    # A real 1e-4 rad base tilt must survive, or gravity direction is silently altered.
    r_base, r_true = _base_alignment_for(1e-4)
    assert not np.array_equal(r_base, np.round(r_base))
    assert np.allclose(r_base, r_true, atol=1e-12)
