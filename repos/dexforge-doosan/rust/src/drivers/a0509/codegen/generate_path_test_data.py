#!/usr/bin/env python3
"""Generate the end-to-end path reference for the A0509 plugin (``../path_test_data.bin``).

The test ``plugins/a0509/tests/plugin.rs`` (``tracks_a_cartesian_path_like_pinocchio``) loads
the built plugin as a host does and tracks this path with ``ik_one`` (near), then checks the
plugin's dynamics along it. Everything it compares against is computed here, independently of
the Rust code:

1. **Path.** From ``Q0`` the flange traces a 10 cm horizontal circle (4 s) and then a 30 cm
   vertical line down and back up (2 x 2 s), each segment on a minimum-jerk profile, with the
   orientation held at the start pose. Sampled every ``DT``.
2. **IK.** Each target is solved with the ssik reference artifact (``a0509_ik.solve``),
   seeded with the previous joint vector; the first (nearest) solution is taken.
3. **Derivatives.** ``qd`` / ``qdd`` by central differences of that joint path.
4. **Dynamics.** Pinocchio on ``a0509.urdf`` (gravity ``(0, 0, -9.81)``): ``rnea(q, qd, qdd)`` and
   ``computeGeneralizedGravity(q)``.

Format (little-endian): ``u32 rows``, ``u32 cols`` (= 37), then ``rows x cols`` f64, each row
``target [x, y, z, qx, qy, qz, qw] | q (6) | qd (6) | qdd (6) | tau (6) | gravity (6)``.

Usage (from the repository root)::

    python repos/dexforge-doosan/rust/src/drivers/a0509/codegen/generate_path_test_data.py
"""

from __future__ import annotations

import importlib.util
import math
import struct
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation as R

CODEGEN = Path(__file__).resolve().parent
DRIVER = CODEGEN.parent
URDF = DRIVER / "a0509.urdf"
OUT = DRIVER / "path_test_data.bin"

Q0 = np.array([0.2, 0.3, 1.6, 0.0, 1.2, 0.0])  # start: arm bent forward, wrist clear of singularities
DT = 0.02  # s (the Rust test accepts any rate; 50 Hz keeps the file small)
RADIUS = 0.10  # m
DROP = 0.30  # m
GRAVITY = np.array([0.0, 0.0, -9.81])
COLS = 37


def min_jerk(s: float) -> float:
    return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def targets(start: np.ndarray) -> list[np.ndarray]:
    c, quat = start[:3, 3], R.from_matrix(start[:3, :3]).as_quat()  # xyzw
    out = []
    n = round(4.0 / DT)
    for k in range(n + 1):
        th = 2.0 * math.pi * min_jerk(k / n)
        out.append(np.r_[c[0] + RADIUS * (math.cos(th) - 1.0), c[1] + RADIUS * math.sin(th), c[2], quat])
    n = round(2.0 / DT)
    for z0, sign in ((c[2], -1.0), (c[2] - DROP, 1.0)):
        for k in range(1, n + 1):
            out.append(np.r_[c[0], c[1], z0 + sign * DROP * min_jerk(k / n), quat])
    return out


def pose_matrix(t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R.from_quat(t[3:]).as_matrix()
    m[:3, 3] = t[:3]
    return m


def main() -> int:
    spec = importlib.util.spec_from_file_location("a0509_ik", CODEGEN / "a0509_ik.py")
    ik = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ik)

    tg = targets(np.asarray(ik.fk(Q0)))
    qs, q = [], Q0.copy()
    for t in tg:
        sols = ik.solve(pose_matrix(t), q_seed=q)
        assert sols, f"no IK solution for {t}"
        q = np.asarray(sols[0].q)
        qs.append(q)
    qs = np.array(qs)
    step = np.abs(np.diff(qs, axis=0)).max()
    assert step < 0.1, f"joint path jumps by {step:.3f} rad"

    model = pin.buildModelFromUrdf(str(URDF))
    model.gravity.linear = GRAVITY
    data = model.createData()
    assert [model.names[i] for i in range(1, 7)] == [f"joint_{i}" for i in range(1, 7)]

    rows = []
    for k in range(1, len(tg) - 1):
        qd = (qs[k + 1] - qs[k - 1]) / (2.0 * DT)
        qdd = (qs[k + 1] - 2.0 * qs[k] + qs[k - 1]) / (DT * DT)
        tau = pin.rnea(model, data, qs[k], qd, qdd)
        g = pin.computeGeneralizedGravity(model, data, qs[k])
        rows.append(np.r_[tg[k], qs[k], qd, qdd, tau, g])
    rows = np.array(rows)
    assert rows.shape[1] == COLS

    with open(OUT, "wb") as f:
        f.write(struct.pack("<II", *rows.shape))
        f.write(rows.astype("<f8").tobytes())
    print(f"wrote {OUT.name}: {rows.shape[0]} samples, max joint step {step:.4f} rad, "
          f"peak |tau| {np.abs(rows[:, 25:31]).max():.2f} N*m (pinocchio {pin.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
