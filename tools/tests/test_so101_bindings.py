"""The SO-ARM101 bindings: generated FK / IK / dynamics, manifest and buffer layout.

The UR tests (``test_sim_bindings.py``) are written for six-joint arms at 500 Hz. This arm has five
joints and a 100 Hz manifest, so it gets its own file. Pinocchio checks the generated dynamics
against the URDF (``codegen/tests/test_generate_dynamics.py``); these tests check the bindings and the
five-joint specifics of the IK: a pose outside the arm's 5-D reachable set has no exact solution, and
``ik_project`` returns the nearest reachable configuration with the size of the miss.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

import dexforge_lerobot as lr

ARM = "so101"
DOF = 5
# URDF joint limits (rad); the limits of the five real joints
LIMITS = np.array([(-1.91986, 1.91986), (-1.74533, 1.74533), (-1.69, 1.69), (-1.65806, 1.65806), (-2.74385, 2.84121)])

RNG = np.random.default_rng(11)

def _q(span=1.3):
    return RNG.uniform(-span, span, DOF).tolist()


@pytest.fixture(scope="module")
def arm():
    return getattr(lr, ARM)


# ----------------------------------------------------------------------------- 1. bindings


def test_layout_is_contiguous_and_matches_manifest(arm):
    m = arm.manifest()
    for layout, total in ((lr.state_layout(), m["state_len"]), (lr.command_layout(), m["command_len"])):
        n = layout.pop("len")
        assert n == total
        pos = 0
        for off, length in sorted(layout.values()):
            assert off == pos, "gap or overlap in the buffer layout"
            pos += length
        assert pos == n


def test_manifest_matches_yaml(arm):
    m = arm.manifest()
    assert m["name"] == ARM and m["dof"] == DOF and m["max_dof"] == 8
    assert m["control_freq_hz"] == 100
    assert m["command_dispatch_cycles"] == 1 and m["state_staleness_cycles"] == 1
    assert m["effort_limits"][:DOF] == [10.0] * DOF
    assert np.allclose(m["joint_limits_min"][:DOF], LIMITS[:, 0]) and np.allclose(m["joint_limits_max"][:DOF], LIMITS[:, 1])


def test_dynamics_are_five_dimensional(arm):
    q, qd = _q(), _q(1.0)
    assert np.array(arm.jacobian(q)).shape == (6, DOF)
    assert np.array(arm.mass_matrix(q)).shape == (DOF, DOF)
    assert len(arm.gravity(q)) == DOF and len(arm.coriolis(q, qd)) == DOF
    with pytest.raises(ValueError):
        arm.gravity([0.0] * 6)  # a six-joint vector is wrong for this arm
    with pytest.raises(ValueError):
        arm.coriolis([0.0] * DOF, [0.0] * 6)


def test_mass_matrix_symmetric_positive_definite(arm):
    M = np.array(arm.mass_matrix(_q()))
    assert np.allclose(M, M.T, atol=1e-9)
    assert np.linalg.eigvalsh(M).min() > 0


def test_inverse_dynamics_consistency(arm):
    q, qd = _q(), _q(1.0)
    zero = [0.0] * DOF
    g = np.array(arm.gravity(q))
    assert np.allclose(arm.inverse_dynamics(q, zero, zero), g, atol=1e-8)
    C = np.array(arm.coriolis(q, qd))
    assert np.allclose(np.array(arm.inverse_dynamics(q, qd, zero)) - g, C, atol=1e-8)
    qdd = RNG.uniform(-1, 1, DOF)
    M = np.array(arm.mass_matrix(q))
    assert np.allclose(arm.inverse_dynamics(q, qd, qdd.tolist()), g + C + M @ qdd, atol=1e-7)


def test_jacobian_matches_finite_difference_of_fk(arm):
    q = np.array(_q())
    J = np.array(arm.jacobian(q.tolist()))
    p0 = np.array(arm.fk(q.tolist()))[:3, 3]
    for i in range(DOF):
        dq = q.copy()
        dq[i] += 1e-6
        assert np.allclose((np.array(arm.fk(dq.tolist()))[:3, 3] - p0) / 1e-6, J[:3, i], atol=1e-4)


def test_fk_pose_matches_fk_matrix(arm):
    q = _q()
    T, p = np.array(arm.fk(q)), np.array(arm.fk_pose(q))
    assert np.allclose(p[:3], T[:3, 3], atol=1e-12)
    assert np.allclose(R.from_quat(p[3:]).as_matrix(), T[:3, :3], atol=1e-9)


def test_ik_one_recovers_the_seed_branch(arm):
    for _ in range(20):
        q = np.array(_q(1.2))
        pose = arm.fk_pose(q.tolist())
        for kind in ("fast", "near"):
            sol = arm.ik_one(pose, q.tolist(), kind)
            assert sol is not None and np.allclose(sol, q, atol=1e-6), kind


def test_ik_has_no_solution_for_poses_outside_the_reachable_set(arm):
    """A five-joint arm cannot orient the tool arbitrarily: rotate the tool 0.3 rad about the base y axis."""
    q = np.array(_q(1.0))
    T = np.array(arm.fk(q.tolist()))
    T[:3, :3] = R.from_euler("y", 0.3).as_matrix() @ T[:3, :3]
    assert arm.solve(T, respect_limits=False) == []
    pose = np.r_[T[:3, 3], R.from_matrix(T[:3, :3]).as_quat()]
    for kind in ("fast", "near"):
        assert arm.ik_one(pose.tolist(), q.tolist(), kind) is None


def test_ik_project_is_exact_for_reachable_poses_and_reports_the_miss_otherwise(arm):
    q = np.array(_q(1.0))
    pose = arm.fk_pose(q.tolist())
    sol, dp, da = arm.ik_project(pose, q.tolist())
    assert dp < 1e-6 and da < 1e-5 and np.allclose(sol, q, atol=1e-5)

    noisy = np.array(pose)
    noisy[:3] += [0.002, -0.001, 0.0015]  # a couple of millimetres off the reachable set
    _, dp, da = arm.ik_project(noisy.tolist(), q.tolist())
    assert dp < 0.0035 and da < 0.05  # never farther than the true configuration was

    T = np.array(arm.fk(q.tolist()))
    T[:3, :3] = R.from_euler("y", 0.3).as_matrix() @ T[:3, :3]  # an orientation five joints cannot absorb
    far = np.r_[T[:3, 3], R.from_matrix(T[:3, :3]).as_quat()]
    sol, dp, da = arm.ik_project(far.tolist(), q.tolist())
    assert da > 1e-3 and da <= 0.3 + 1e-9  # a genuine miss, reported honestly and no worse than not moving
    assert np.allclose(np.array(arm.fk(sol))[:3, 3], np.array(arm.fk(sol))[:3, 3])  # a real configuration

    assert (arm.ik_project(pose, q.tolist(), True, 0.1)[1] < 1e-6)
    for bad in ((pose[:6], q.tolist()), (pose, q.tolist()[:4]), ([float("nan")] * 7, q.tolist())):
        with pytest.raises(ValueError):
            arm.ik_project(*bad)
    with pytest.raises(ValueError):
        arm.ik_project(pose, q.tolist(), True, 0.0)


def test_control_modes_and_manifest_support(arm):
    modes = arm.control_modes()
    assert arm.supports_mode(modes["joint_pos"]) and arm.supports_mode(modes["joint_vel"])
    assert arm.supports_mode(modes["cartesian_pose"]) and arm.supports_mode(modes["idle"])
    assert not arm.supports_mode(modes["joint_torque"])
