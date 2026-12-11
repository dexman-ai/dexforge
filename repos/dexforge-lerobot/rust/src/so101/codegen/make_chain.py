#!/usr/bin/env python3
"""Write the five-joint kinematic chain of the SO-101 from ``so101.urdf``.

``codegen/generate_dynamics.py`` takes the arm's kinematics from an ssik-style artifact: a module with
``DOF``, ``_JOINT_AXES``, ``_JOINT_T_LEFTS`` and ``_JOINT_T_RIGHTS`` such that

    T(q) = prod_i  T_left[i] . Rot(axis[i], q_i) . T_right[i]

ssik builds that module only for full 6R and 7R chains, and the SO-101 has five joints, so this
script writes it straight from the URDF instead (no ssik, no virtual joint). Per actuated joint,
``T_left`` is the product of the fixed ``<origin>`` transforms since the previous actuated joint
(including this joint's own origin), ``axis`` is the URDF axis in the joint frame, and ``T_right`` is
the identity except after the last joint, where it is the fixed transform to the end-effector link.
The chain is therefore exactly the URDF's, in the URDF's base frame (the dynamics generator's
base-alignment rotation comes out as the identity).

Usage (writes ``so101_chain.py`` next to this script)::

    python repos/dexforge-lerobot/rust/src/so101/codegen/make_chain.py
    python codegen/generate_dynamics.py --artifact repos/dexforge-lerobot/rust/src/so101/codegen/so101_chain.py \\
        --urdf repos/dexforge-lerobot/rust/src/so101/so101.urdf --base base_link --ee gripper_frame_link \\
        --arm so101 --output repos/dexforge-lerobot/rust/src/so101/generated_dynamics.rs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT / "codegen"))

from generate_dynamics import (  # noqa: E402
    _normalize_axis,
    _urdf_origin_transform,
    order_urdf_chain,
    parse_urdf_joints,
)

EXPECTED = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _t(jt) -> np.ndarray:
    return np.array(_urdf_origin_transform(jt).tolist(), dtype=np.float64)


def build_chain(urdf: Path, base: str, ee: str):
    chain = order_urdf_chain(parse_urdf_joints(urdf), base, ee)
    lefts, axes, rights = [], [], []
    pending = np.eye(4)
    for jt in chain:
        pending = pending @ _t(jt)
        if jt.actuated:
            if jt.jtype != "revolute":
                raise ValueError(f"{jt.name}: only revolute joints are expected, got {jt.jtype}")
            lefts.append(pending)
            axes.append(np.array(_normalize_axis(jt.axis, jt.name)))
            rights.append(np.eye(4))
            pending = np.eye(4)
    rights[-1] = pending  # fixed transform(s) after the last actuated joint, to the end-effector link
    names = [jt.name for jt in chain if jt.actuated]
    if names != EXPECTED:
        raise ValueError(f"expected the five arm joints {EXPECTED}, found {names}")
    return names, lefts, axes, rights


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--urdf", type=Path, default=HERE.parent / "so101.urdf")
    ap.add_argument("--base", default="base_link")
    ap.add_argument("--ee", default="gripper_frame_link")
    ap.add_argument("--out", type=Path, default=HERE / "so101_chain.py")
    a = ap.parse_args()

    names, lefts, axes, rights = build_chain(a.urdf, a.base, a.ee)
    fmt = lambda arrs: "[\n" + "".join(f"    {np.asarray(x).tolist()!r},\n" for x in arrs) + "]"
    a.out.write_text(
        f'''"""Five-joint SO-101 chain, written by make_chain.py from so101.urdf. Do not edit by hand.

T(q) = prod_i T_left[i] . Rot(axis[i], q_i) . T_right[i]   (the ssik artifact layout that
codegen/generate_dynamics.py reads; no ssik and no virtual joint involved).
"""

BASE_LINK = {a.base!r}
EE_LINK = {a.ee!r}
DOF = {len(names)}
JOINT_NAMES = {names!r}

_JOINT_AXES = {fmt(axes)}

_JOINT_T_LEFTS = {fmt(lefts)}

_JOINT_T_RIGHTS = {fmt(rights)}
'''
    )
    print(f"wrote {a.out} ({len(names)} joints: {', '.join(names)})")


if __name__ == "__main__":
    main()
