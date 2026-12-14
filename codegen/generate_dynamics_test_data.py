#!/usr/bin/env python3
"""Pinocchio ground-truth generator for the dexforge dynamics kernels.

The dexforge codegen (``codegen/generate_dynamics.py``) emits the manipulator
dynamics — ``gravity``, ``mass_matrix``, ``coriolis`` and ``inverse_dynamics`` —
as pure ``#![no_std]`` Rust derived symbolically from the arm's kinematic chain
and the link inertials in its URDF (``gravity`` and ``mass_matrix`` from the
potential and kinetic energy, ``coriolis`` by recursive Newton-Euler).

To *prove* that generated Rust is correct, this one-time script computes an
independent ground truth with **Pinocchio**
(https://github.com/stack-of-tasks/pinocchio):

* Sample ``N`` (default **1_000**) random, physically valid joint states
  ``(q, qd, qdd)`` with ``q`` inside the arm's mechanical joint limits and
  ``qd``/``qdd`` inside symmetric velocity/acceleration envelopes.
* For each state, evaluate with Pinocchio:

  - gravity torque ``g(q) = computeGeneralizedGravity``
  - mass matrix ``M(q)`` via ``crba`` (symmetrised)
  - Coriolis/centrifugal torque ``C(q, qd) qd`` via ``computeCoriolisMatrix``
  - inverse-dynamics torque ``tau = rnea(q, qd, qdd)``

* Write a compact little-endian ``f64`` binary blob
  (``dynamics_test_data.bin``). The driver's ``dynamics_parity`` test (in its
  ``mod.rs``) compares dexforge against this golden reference through the
  shared ``dexhal/conformance/datasets.rs`` — **Pinocchio is not needed to run
  the tests**.

## Conventions (read before trusting a mismatch)

**Joint order.** Pinocchio ``model.nv`` indices follow the URDF actuated-joint
order (for the UR5: ``shoulder_pan``, ``shoulder_lift``, ``elbow``,
``wrist_1``, ``wrist_2``, ``wrist_3``). dexforge's generated dynamics use the
same ordering as the ssik artifact / URDF serial chain. The script prints the
Pinocchio joint names at generation time — they must line up with the driver.

**Gravity sign.** Both sides use the same base-frame gravitational
acceleration vector (default ``[0, 0, -9.81]``). Pinocchio stores it on
``model.gravity.linear``; dexforge takes it as the ``gravity`` / ``g_world``
argument to ``gravity`` and ``inverse_dynamics``. A flipped sign looks like
every gravity torque (and the static part of inverse dynamics) flipping sign.
With a non-default ``--gravity``, pass the printed vector to the arm's
``check_dynamics`` call instead of ``DEFAULT_GRAVITY``.

**Same URDF.** The Pinocchio model and the generated Rust must be sourced from
the *same* URDF the driver was built from, so the only thing under test is the
dexforge symbolic-to-Rust pipeline. After any change to the URDF, regenerate
both this dataset and ``generated_dynamics.rs``: a dataset from the new URDF
checked against dynamics from the old one differs by about the size of the
change (a ``pi/2`` rounded to eight digits moves gravity torque by ~1e-6 N·m),
which is why the parity tolerance is 1e-9.

Usage::

    pip install pin numpy
    python codegen/generate_dynamics_test_data.py \\
        --urdf repos/dexforge-ur/rust/src/drivers/ur5/ur5.urdf \\
        --output-dir repos/dexforge-ur/rust/src/drivers/ur5 \\
        --arm ur5 --samples 1000 --seed 0
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

_CODEGEN_DIR = Path(__file__).resolve().parent
if str(_CODEGEN_DIR) not in sys.path:
    sys.path.insert(0, str(_CODEGEN_DIR))

from generate_dynamics import (  # noqa: E402
    _normalize_axis,
    build_fk,
    compute_base_alignment_rotation,
    extract_base_ee_links,
    extract_chain,
    load_artifact,
    order_urdf_chain,
    parse_urdf_joints,
)

_DEFAULT_SAMPLES = 1_000
_DEFAULT_QD_LIMIT = 1.0
_DEFAULT_QDD_LIMIT = 2.0
_DEFAULT_GRAVITY = (0.0, 0.0, -9.81)


def _format_f64(x: float) -> str:
    return repr(float(x))


def _symmetrize_mass_matrix(m: np.ndarray) -> np.ndarray:
    """Pinocchio CRBA fills only the upper triangle; mirror it."""
    upper = np.triu(m)
    return upper + upper.T - np.diag(np.diag(upper))


def _resolve_chain_endpoints(
    urdf_path: Path,
    base_link: Optional[str] = None,
    ee_link: Optional[str] = None,
    arm: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve ``(base_link, ee_link)`` for *urdf_path* when not explicitly provided."""
    if base_link is not None and ee_link is not None:
        return base_link, ee_link

    root = ET.parse(urdf_path).getroot()
    link_names = {l.get("name") for l in root.findall("link") if l.get("name")}

    candidates: List[Tuple[Optional[str], Optional[str]]] = []
    if output_dir is not None:
        ik_rs = output_dir / "ik_solver.rs"
        if ik_rs.is_file():
            text = ik_rs.read_text(encoding="utf-8")
            mb = re.search(r'BASE_LINK\s*:\s*&str\s*=\s*"([^"]+)"', text)
            me = re.search(r'EE_LINK\s*:\s*&str\s*=\s*"([^"]+)"', text)
            if mb or me:
                candidates.append((mb.group(1) if mb else None, me.group(1) if me else None))
        for art_path in (
            *sorted(output_dir.glob("*_ik.py")),
            *sorted(output_dir.glob("codegen/*_ik.py")),
        ):
            try:
                candidates.append(extract_base_ee_links(load_artifact(str(art_path))))
            except Exception:  # noqa: BLE001
                pass

    arm_stem = arm or urdf_path.stem
    try:
        candidates.append(extract_base_ee_links(load_artifact(f"{arm_stem}_ik")))
    except Exception:  # noqa: BLE001
        pass

    for cand_b, cand_e in candidates:
        b = base_link or cand_b
        e = ee_link or cand_e
        if b in link_names and e in link_names:
            try:
                order_urdf_chain(parse_urdf_joints(urdf_path), base_link=b, ee_link=e)
                return b, e
            except ValueError:
                continue

    return base_link, ee_link


def _resolve_urdf_chain(
    urdf_path: Path,
    base_link: Optional[str] = None,
    ee_link: Optional[str] = None,
    arm: Optional[str] = None,
    output_dir: Optional[Path] = None,
):
    """Resolve and order the selected ``base_link -> ee_link`` URDF joint chain."""
    b, e = _resolve_chain_endpoints(
        urdf_path,
        base_link=base_link,
        ee_link=ee_link,
        arm=arm,
        output_dir=output_dir,
    )
    joints = parse_urdf_joints(urdf_path)
    if b is None and e is None:
        actuated = [jt for jt in joints if jt.actuated]
        act_parents = {jt.parent for jt in actuated}
        act_children = {jt.child for jt in actuated}
        starts = [jt.parent for jt in actuated if jt.parent not in act_children]
        ends = [jt.child for jt in actuated if jt.child not in act_parents]
        if len(starts) == 1 and len(ends) == 1:
            chain = order_urdf_chain(joints, base_link=starts[0], ee_link=ends[0])
        else:
            chain = order_urdf_chain(joints, base_link=None, ee_link=None)
    else:
        chain = order_urdf_chain(joints, base_link=b, ee_link=e)

    if not chain:
        raise ValueError(
            f"URDF chain is empty for {urdf_path} (base={b!r}, ee={e!r})"
        )
    return chain


def _resolve_base_alignment_rotation(
    urdf_path: Path,
    chain,
    arm: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> np.ndarray:
    """Compute ``R_base`` mapping URDF base -> ssik artifact base frame when available."""
    n_act = sum(1 for jt in chain if jt.actuated)
    arm_stem = arm or urdf_path.stem
    artifact_candidates: List[str] = []
    if output_dir is not None:
        exact_matches = [
            output_dir / f"{arm_stem}_ik.py",
            output_dir / "codegen" / f"{arm_stem}_ik.py",
        ]
        for p in exact_matches:
            if p.is_file():
                artifact_candidates.append(str(p))
        for art_path in (
            *sorted(output_dir.glob("*_ik.py")),
            *sorted(output_dir.glob("codegen/*_ik.py")),
        ):
            if str(art_path) not in artifact_candidates:
                artifact_candidates.append(str(art_path))
    artifact_candidates.append(f"{arm_stem}_ik")

    for cand in artifact_candidates:
        try:
            mod = load_artifact(cand)
            t_lefts, axes, t_rights, n = extract_chain(mod)
            if n != n_act:
                continue
            _, _, frames = build_fk(t_lefts, axes, t_rights)
            return compute_base_alignment_rotation(axes, frames, chain)
        except Exception:  # noqa: BLE001
            continue
    return np.eye(3, dtype=np.float64)


def _build_chain_urdf_xml(
    urdf_path: Path,
    base_link: Optional[str] = None,
    ee_link: Optional[str] = None,
    arm: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> str:
    """Build a minimal URDF XML containing only the selected ``base_link -> ee_link`` chain.

    Restricts the model to the exact serial chain used by
    ``generate_dynamics.build_dynamics``:

    * ``base_link`` becomes the root link of the URDF (so any non-identity
      transform above ``base_link`` is excluded and gravity is expressed in
      ``base_link``'s frame).
    * Side branches and any joints past ``ee_link`` (such as actuated gripper
      fingers) are excluded.
    * Child links at or after the first actuated joint on the chain retain
      ``<inertial>`` blocks, matching ``generate_dynamics.build_bodies``.
    """
    chain = _resolve_urdf_chain(
        urdf_path,
        base_link=base_link,
        ee_link=ee_link,
        arm=arm,
        output_dir=output_dir,
    )

    moving_child_links = set()
    seen_actuated = False
    for jt in chain:
        if jt.actuated:
            seen_actuated = True
        if seen_actuated:
            moving_child_links.add(jt.child)
    chain_links = {chain[0].parent} | {jt.child for jt in chain}

    root = ET.parse(urdf_path).getroot()
    out_root = ET.Element("robot", root.attrib)
    for link in root.findall("link"):
        lname = link.get("name")
        if lname not in chain_links:
            continue
        link_copy = ET.Element("link", link.attrib)
        if lname in moving_child_links:
            inertial = link.find("inertial")
            if inertial is not None:
                link_copy.append(inertial)
        out_root.append(link_copy)

    joint_by_name = {j.get("name"): j for j in root.findall("joint")}
    for jt in chain:
        orig_j = joint_by_name[jt.name]
        j_copy = ET.fromstring(ET.tostring(orig_j, encoding="unicode"))
        if jt.actuated:
            ux, uy, uz = _normalize_axis(jt.axis, jt.name)
            axis_el = j_copy.find("axis")
            if axis_el is None:
                axis_el = ET.SubElement(j_copy, "axis")
            axis_el.set("xyz", f"{ux} {uy} {uz}")
            if jt.jtype in ("revolute", "prismatic") and j_copy.find("limit") is None:
                ET.SubElement(
                    j_copy,
                    "limit",
                    {
                        "effort": "100.0",
                        "lower": "-3.141592653589793",
                        "upper": "3.141592653589793",
                        "velocity": "10.0",
                    },
                )
        out_root.append(j_copy)

    return ET.tostring(out_root, encoding="unicode")


def build_dataset(
    urdf_path: Path,
    samples: int,
    seed: int,
    qd_limit: float,
    qdd_limit: float,
    gravity: Tuple[float, float, float],
    base_link: Optional[str] = None,
    ee_link: Optional[str] = None,
    arm: Optional[str] = None,
    output_dir: Optional[Path] = None,
):
    """Sample states and compute Pinocchio g, M, C·qd, and RNEA torques.

    :returns: ``(dof, joint_names, cases)`` where each case is
        ``(q, qd, qdd, g, M, c, tau)``.
    """
    import pinocchio as pin

    chain = _resolve_urdf_chain(
        urdf_path,
        base_link=base_link,
        ee_link=ee_link,
        arm=arm,
        output_dir=output_dir,
    )
    r_base = _resolve_base_alignment_rotation(
        urdf_path,
        chain,
        arm=arm,
        output_dir=output_dir,
    )
    xml_str = _build_chain_urdf_xml(
        urdf_path,
        base_link=base_link,
        ee_link=ee_link,
        arm=arm,
        output_dir=output_dir,
    )
    model = pin.buildModelFromXML(xml_str)
    # Express the kinematics-frame gravity vector in the URDF root frame.
    model.gravity.linear = r_base.T @ np.asarray(gravity, dtype=np.float64)
    data = model.createData()
    dof = int(model.nv)

    # Skip the universe/root name; actuated joints are 1..njoints-1 for a
    # simple serial arm loaded from URDF.
    joint_names = [model.names[i] for i in range(1, model.njoints)]
    print(
        f"[generate_dynamics_test_data] Pinocchio joint order ({dof} DOF): "
        f"{joint_names}",
        file=sys.stderr,
    )
    print(
        f"[generate_dynamics_test_data] gravity.linear = {tuple(model.gravity.linear)} "
        f"(must match dexforge gravity / g_world argument)",
        file=sys.stderr,
    )

    lower = np.asarray(model.lowerPositionLimit, dtype=np.float64)
    upper = np.asarray(model.upperPositionLimit, dtype=np.float64)
    finite = np.isfinite(lower) & np.isfinite(upper)
    lower = np.where(finite, lower, -np.pi)
    upper = np.where(finite, upper, np.pi)

    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(samples):
        q = rng.uniform(lower, upper)
        qd = rng.uniform(-qd_limit, qd_limit, dof)
        qdd = rng.uniform(-qdd_limit, qdd_limit, dof)

        g = np.asarray(pin.computeGeneralizedGravity(model, data, q), dtype=np.float64)

        pin.crba(model, data, q)
        mass = _symmetrize_mass_matrix(np.asarray(data.M, dtype=np.float64))

        pin.computeCoriolisMatrix(model, data, q, qd)
        c_mat = np.asarray(data.C, dtype=np.float64)
        c_vec = c_mat @ qd

        tau = np.asarray(pin.rnea(model, data, q, qd, qdd), dtype=np.float64)

        cases.append((q, qd, qdd, g, mass, c_vec, tau))
    return dof, joint_names, cases


def _pack_cases(dof: int, cases: Sequence) -> bytes:
    """Little-endian f64 blob: per case q,qd,qdd,g,M_row_major,c,tau."""
    parts: List[bytes] = []
    for q, qd, qdd, g, mass, c_vec, tau in cases:
        row = np.concatenate(
            [
                np.asarray(q, dtype=np.float64).reshape(-1),
                np.asarray(qd, dtype=np.float64).reshape(-1),
                np.asarray(qdd, dtype=np.float64).reshape(-1),
                np.asarray(g, dtype=np.float64).reshape(-1),
                np.asarray(mass, dtype=np.float64).reshape(-1),
                np.asarray(c_vec, dtype=np.float64).reshape(-1),
                np.asarray(tau, dtype=np.float64).reshape(-1),
            ]
        )
        # q,qd,qdd,g (4*dof) + M (dof*dof) + c,tau (2*dof)
        expected = 6 * dof + dof * dof
        if row.size != expected:
            raise RuntimeError(f"case width {row.size} != expected {expected}")
        parts.append(row.astype("<f8", copy=False).tobytes())
    return b"".join(parts)


def rust_gravity_arg(gravity: Sequence[float]) -> str:
    """Gravity argument for the arm's ``crate::datasets::check_dynamics`` call.

    The dataset bakes in the gravity it was generated with, so a non-default
    ``--gravity`` must be passed to the parity test in the arm's ``mod.rs``.
    """
    if tuple(float(v) for v in gravity) == _DEFAULT_GRAVITY:
        return "&crate::datasets::DEFAULT_GRAVITY"
    return "&[" + ", ".join(_format_f64(v) for v in gravity) + "]"


def write_ground_truth(
    urdf: Path,
    output_dir: Path,
    arm: Optional[str] = None,
    samples: int = _DEFAULT_SAMPLES,
    seed: int = 0,
    qd_limit: float = _DEFAULT_QD_LIMIT,
    qdd_limit: float = _DEFAULT_QDD_LIMIT,
    gravity: Tuple[float, float, float] = _DEFAULT_GRAVITY,
    base_link: Optional[str] = None,
    ee_link: Optional[str] = None,
) -> Path:
    """Generate the Pinocchio golden dataset ``dynamics_test_data.bin`` into *output_dir*.

    The arm's ``mod.rs`` runs it through the shared
    ``dexhal/conformance/datasets.rs`` (``crate::datasets::check_dynamics``).

    :returns: path of the written ``dynamics_test_data.bin``.
    """
    try:
        import pinocchio  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Pinocchio not installed. Install with `pip install pin`."
        ) from exc

    arm_name = arm or urdf.stem
    dof, joint_names, cases = build_dataset(
        urdf,
        samples,
        seed,
        qd_limit,
        qdd_limit,
        gravity,
        base_link=base_link,
        ee_link=ee_link,
        arm=arm_name,
        output_dir=output_dir,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = output_dir / "dynamics_test_data.bin"
    blob = _pack_cases(dof, cases)
    bin_path.write_bytes(blob)
    print(
        f"[generate_dynamics_test_data] wrote {bin_path} ({len(blob)} bytes, "
        f"{len(cases)} cases, joints {', '.join(joint_names)}); parity test gravity "
        f"argument: {rust_gravity_arg(gravity)}",
        file=sys.stderr,
    )
    return bin_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        required=True,
        help="URDF carrying <inertial> blocks (same one the generated Rust used).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Driver directory that receives dynamics_test_data.bin.",
    )
    parser.add_argument("--arm", default=None, help="Arm name for docs (default: URDF stem).")
    parser.add_argument(
        "--base",
        default=None,
        help="Base link name in the URDF (defaults to artifact BASE_LINK or URDF root).",
    )
    parser.add_argument(
        "--ee",
        default=None,
        help="End-effector link name in the URDF (defaults to artifact EE_LINK or URDF leaf).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=_DEFAULT_SAMPLES,
        help=f"Number of random joint states (default: {_DEFAULT_SAMPLES}).",
    )
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed (default: 0).")
    parser.add_argument(
        "--qd-limit",
        type=float,
        default=_DEFAULT_QD_LIMIT,
        help="Symmetric joint velocity envelope in rad/s (default: 1.0).",
    )
    parser.add_argument(
        "--qdd-limit",
        type=float,
        default=_DEFAULT_QDD_LIMIT,
        help="Symmetric joint acceleration envelope in rad/s^2 (default: 2.0).",
    )
    parser.add_argument(
        "--gravity",
        type=float,
        nargs=3,
        metavar=("GX", "GY", "GZ"),
        default=_DEFAULT_GRAVITY,
        help="Base-frame gravity vector (default: 0 0 -9.81).",
    )
    args = parser.parse_args(argv)

    if not args.urdf.exists():
        print(f"[generate_dynamics_test_data] ERROR: URDF not found: {args.urdf}", file=sys.stderr)
        return 1

    try:
        write_ground_truth(
            urdf=args.urdf,
            output_dir=args.output_dir,
            arm=args.arm,
            samples=args.samples,
            seed=args.seed,
            qd_limit=args.qd_limit,
            qdd_limit=args.qdd_limit,
            gravity=tuple(args.gravity),
            base_link=args.base,
            ee_link=args.ee,
        )
    except ImportError as exc:
        print(f"[generate_dynamics_test_data] ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — surface Pinocchio/URDF failures
        print(f"[generate_dynamics_test_data] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
