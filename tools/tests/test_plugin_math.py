"""`dexforge_ur.PluginMath`: a driver plugin's model loaded through dexhal_plugin, as the kernel does."""

import sys
from pathlib import Path

import numpy as np
import pytest

import dexforge_ur as ur

_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_TARGET = Path(__file__).resolve().parents[2] / "repos" / "dexforge-ur" / "target"


def _plugin(name):
    found = [p for prof in ("release", "debug") for p in (_TARGET / prof).glob(f"*_{name}{_EXT}")]
    if not found:
        pytest.skip(f"{name} plugin not built (cargo build --release in repos/dexforge-ur)")
    return max(found, key=lambda p: p.stat().st_mtime)


@pytest.fixture(params=["ur5", "ur3e"])
def pair(request):
    return ur.PluginMath(str(_plugin(request.param))), getattr(ur, request.param)


def test_matches_the_generated_bindings(pair):
    math, arm = pair
    assert math.dof == 6 and not math.is_calibrated
    q = [0.3, -1.2, 1.4, -0.5, 1.1, 3.0]
    np.testing.assert_allclose(math.fk_pose(q), arm.fk_pose(q), atol=1e-12)


def test_seeded_ik_all_is_on_the_seed_turn_and_ordered_by_travel(pair):
    math, _ = pair
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.1, 3.0])
    pose = math.fk_pose(q.tolist())
    seed = q.copy()
    seed[5] -= 2 * np.pi  # same branch, one turn down (inside the ±2π limit)
    sols = [np.asarray(s) for s in math.ik_all(pose, seed.tolist())]
    np.testing.assert_allclose(sols[0], seed, atol=1e-6)
    travel = [np.linalg.norm(s - seed) for s in sols]
    assert travel == sorted(travel)
    assert len(math.ik_all(pose)) == len(sols)
    np.testing.assert_allclose(math.ik_one(pose, seed.tolist()), seed, atol=1e-6)


def test_rejects_bad_input(pair):
    math, _ = pair
    with pytest.raises(ValueError):
        math.fk_pose([0.0] * 5)
    with pytest.raises(ValueError):
        math.ik_all([0.0] * 6)
    with pytest.raises(ValueError):
        math.ik_one([0.4, 0, 0.4, 0, 0, 0, 1], [0.0] * 6, "bogus")
    with pytest.raises(RuntimeError):
        ur.PluginMath(str(_TARGET / "missing" / f"nothing{_EXT}"))
