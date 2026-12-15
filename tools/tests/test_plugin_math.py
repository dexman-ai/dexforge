"""`dexforge_plugin.PluginMath`: an arm's model loaded from its driver plugin, as the kernel loads it.

Every arm whose plugin is built is checked against its ssik reference dataset
(`test_data.bin`, the data the Rust tests use), so the path Python takes to the
arm math (plugin C ABI, padding, pose conversion) is tested end to end. An arm
whose plugin is missing is skipped, except the UR arms when
`DEXFORGE_REQUIRE_PLUGINS=1` (CI builds those).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from dexforge_plugin import PluginMath

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "codegen"))
import ik_test_data  # noqa: E402

_PREFIX = "" if sys.platform == "win32" else "lib"
_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")

# Arm -> vendor repo (`repos/dexforge-<vendor>`), for the arms with a reference dataset.
ARMS = {
    "ur5": "ur",
    "ur3e": "ur",
    "z1": "unitree",
    "piper": "agilex",
    "franka_panda": "franka",
    "xarm7": "ufactory",
    "rizon4": "flexiv",
    "rizon10": "flexiv",
}
_REQUIRED = ("ur5", "ur3e")
_CASES = 40


def _target(arm):
    return _REPO / "repos" / f"dexforge-{ARMS[arm]}" / "target"


def _plugin(arm):
    name = f"{_PREFIX}dexforge_{ARMS[arm]}_{arm}{_EXT}"
    found = [p for p in (_target(arm) / prof / name for prof in ("release", "debug")) if p.is_file()]
    if not found:
        note = f"{name} not built (cargo build --release --workspace in repos/dexforge-{ARMS[arm]})"
        if arm in _REQUIRED and os.environ.get("DEXFORGE_REQUIRE_PLUGINS", "0") not in ("", "0"):
            pytest.fail(note)
        pytest.skip(note)
    return max(found, key=lambda p: p.stat().st_mtime)


@pytest.fixture(scope="module", params=sorted(ARMS))
def arm(request):
    """`(name, PluginMath, reference cases)` of one arm."""
    math = PluginMath(str(_plugin(request.param)))
    cases = [c for c in ik_test_data.load_arm_test_data(request.param, _REPO).cases if not c.singular]
    return request.param, math, cases[:_CASES]


def _matrix(pose):
    """4x4 transform of a `[x, y, z, qx, qy, qz, qw]` pose."""
    x, y, z, w = pose[3:]
    t = np.eye(4)
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = pose[:3]
    return t


def test_fk_matches_the_reference_dataset(arm):
    name, math, cases = arm
    assert math.dof == len(cases[0].q_fk) and not math.is_calibrated
    for c in cases:
        np.testing.assert_allclose(
            _matrix(math.fk_pose(list(c.q_fk))), np.reshape(c.tf, (4, 4)), atol=1e-9, err_msg=name
        )


def test_ik_solutions_reach_the_reference_poses(arm):
    name, math, cases = arm
    solved = 0
    for c in cases:
        q_ref = np.asarray(c.q_fk)
        pose = math.fk_pose(q_ref.tolist())
        target = _matrix(pose)
        sols = math.ik_all(pose, q_ref.tolist())
        solved += bool(sols)
        for q in sols:
            np.testing.assert_allclose(_matrix(math.fk_pose(q)), target, atol=1e-5, err_msg=name)
        # Seeded: ordered by joint travel from the seed, and the same set as unseeded.
        travel = [np.linalg.norm(np.asarray(q) - q_ref) for q in sols]
        assert travel == sorted(travel), name
        assert len(math.ik_all(pose)) == len(sols), name
        # `ik_one` near a seed at the true configuration returns that configuration.
        near = math.ik_one(pose, q_ref.tolist())
        assert near is not None, name
        np.testing.assert_allclose(near, q_ref, atol=1e-5, err_msg=name)
    assert solved >= 0.9 * len(cases), f"{name}: ik_all solved {solved} of {len(cases)} poses"


@pytest.mark.parametrize("name", ["ur5", "ur3e"])
def test_seeded_ik_all_is_on_the_seed_turn(name):
    math = PluginMath(str(_plugin(name)))
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.1, 3.0])
    pose = math.fk_pose(q.tolist())
    seed = q.copy()
    seed[5] -= 2 * np.pi  # same branch, one turn down (inside the ±2π limit)
    sols = [np.asarray(s) for s in math.ik_all(pose, seed.tolist())]
    np.testing.assert_allclose(sols[0], seed, atol=1e-6)
    np.testing.assert_allclose(math.ik_one(pose, seed.tolist()), seed, atol=1e-6)


def test_rejects_bad_input(arm):
    name, math, cases = arm
    q = list(cases[0].q_fk)
    pose = math.fk_pose(q)
    with pytest.raises(ValueError):
        math.fk_pose(q[:-1])
    with pytest.raises(ValueError):
        math.ik_all(pose[:-1])
    with pytest.raises(ValueError):
        math.ik_all(pose, q + [0.0])
    with pytest.raises(ValueError):
        math.ik_one(pose, q, "bogus")
    with pytest.raises(RuntimeError):
        PluginMath(str(_target(name) / "missing" / f"nothing{_EXT}"))
