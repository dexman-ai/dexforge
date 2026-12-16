#!/usr/bin/env python3
"""Shared binary format for ssik IK reference data.

Each arm's reference dataset lives in ``test_data.bin`` in the arm's driver
directory (``repos/dexforge-<oem>/rust/src/drivers/<arm>/``). Rust tests read
it with ``include_bytes!`` through the shared ``dexhal/conformance/datasets.rs``
(``ssik_version``, ``ik_cases``), which every OEM crate includes once as
``crate::datasets``.

Binary layout of ``test_data.bin`` (all integers and floats little-endian):
  - ``magic``: 4 bytes ``b"DXIK"``
  - ``format_version``: ``u32`` (``1``)
  - ``ver_len``: ``u32`` byte length of UTF-8 ``ssik_version`` string
  - ``ssik_version``: ``ver_len`` UTF-8 bytes (e.g. ``b"1.2.3"``)
  - ``dof``: ``u32``
  - ``n_cases``: ``u32``
  - ``allow_refinement``: ``u32`` (``0`` or ``1``)
  - ``refinement_max_iters``: ``u32``
  - ``cases[n_cases]``:
      - ``q_fk[dof]``: ``f64`` configuration used to generate ``tf = fk(q_fk)``
      - ``tf[16]``: ``f64`` row-major 4x4 SE(3) target pose
      - ``singular``: ``u32`` (``0`` for strict/non-singular, ``1`` for singular)
      - ``n_sols``: ``u32`` number of reference IK solutions
      - ``solutions[n_sols * dof]``: ``f64`` flattened reference joint solutions
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

_CODEGEN_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODEGEN_DIR.parent

MAGIC = b"DXIK"
FORMAT_VERSION = 1


def iter_oem_driver_roots(repo_root: Path) -> Iterable[Path]:
    """Yield ``repos/dexforge-*/rust/src/drivers`` directories for every OEM package."""
    repos = repo_root / "repos"
    if repos.is_dir():
        for drivers in sorted(repos.glob("dexforge-*/rust/src/drivers")):
            if drivers.is_dir():
                yield drivers


def resolve_arm_driver_dir(repo_root: Path, arm: str) -> Optional[Path]:
    """Resolve the on-disk driver directory for *arm*, or ``None``."""
    arm = str(arm)
    for drivers_root in iter_oem_driver_roots(repo_root):
        candidate = drivers_root / arm
        if candidate.is_dir():
            return candidate
    return None


def list_known_arms(repo_root: Path) -> List[str]:
    """Return the arm directories under the OEM driver trees: those holding an ``arm.rs``.

    Other directories next to them (shared generators such as ``rizon_codegen``)
    are not arms and have no reference dataset.
    """
    arms: List[str] = []
    for drivers_root in iter_oem_driver_roots(repo_root):
        for child in sorted(drivers_root.iterdir()):
            if (child / "arm.rs").is_file():
                arms.append(child.name)
    return sorted(set(arms))


@dataclass(frozen=True)
class IKCase:
    """Single FK/IK reference test case."""

    q_fk: List[float]
    tf: List[float]
    solutions: List[List[float]]
    singular: bool = False


@dataclass(frozen=True)
class IKDataset:
    """Unpacked IK reference dataset for an arm."""

    ssik_version: str
    dof: int
    allow_refinement: bool
    refinement_max_iters: int
    cases: List[IKCase]


def get_locked_ssik_version(repo_root: Optional[Path] = None) -> str:
    """Read the pinned ssik version from ``pyproject.toml``."""
    root = repo_root or _REPO_ROOT
    pyproject_file = root / "pyproject.toml"
    if not pyproject_file.is_file():
        raise FileNotFoundError(f"pyproject.toml not found at {pyproject_file}")
    content = pyproject_file.read_text(encoding="utf-8")
    match = re.search(r'["\']ssik==([^"\'\s]+)["\']', content)
    if match:
        return match.group(1)
    raise ValueError(f"Could not find 'ssik==<version>' in {pyproject_file}")


def get_installed_ssik_version(repo_root: Optional[Path] = None) -> str:
    """Return the installed ``ssik.__version__`` and verify it matches ``pyproject.toml``."""
    locked = get_locked_ssik_version(repo_root)
    try:
        import ssik
    except ImportError as exc:
        raise RuntimeError("Cannot verify ssik version: ssik is not installed") from exc
    installed = getattr(ssik, "__version__", None)
    if not installed or installed == "unknown":
        raise RuntimeError("Cannot verify ssik version: ssik.__version__ is unavailable")
    if installed != locked:
        raise RuntimeError(
            f"Installed ssik version ({installed}) does not match "
            f"pyproject.toml ({locked}). Install with: pip install ssik=={locked}"
        )
    return installed


def pack_ik_test_data(
    ssik_version: str,
    dof: int,
    cases: Sequence[IKCase],
    allow_refinement: bool = False,
    refinement_max_iters: int = 15,
) -> bytes:
    """Serialize an IK reference dataset into the ``DXIK`` binary format."""
    ver_bytes = ssik_version.encode("utf-8")
    parts: List[bytes] = [
        MAGIC,
        struct.pack("<II", FORMAT_VERSION, len(ver_bytes)),
        ver_bytes,
        struct.pack(
            "<IIII",
            int(dof),
            len(cases),
            1 if allow_refinement else 0,
            int(refinement_max_iters),
        ),
    ]
    for idx, c in enumerate(cases):
        q_arr = np.asarray(c.q_fk, dtype="<f8").reshape(-1)
        tf_arr = np.asarray(c.tf, dtype="<f8").reshape(-1)
        if q_arr.size != dof:
            raise ValueError(f"case {idx}: q_fk len {q_arr.size} != dof {dof}")
        if tf_arr.size != 16:
            raise ValueError(f"case {idx}: tf len {tf_arr.size} != 16")
        n_sols = len(c.solutions)
        if n_sols > 0:
            sols_arr = np.asarray(c.solutions, dtype="<f8").reshape(-1)
            if sols_arr.size != n_sols * dof:
                raise ValueError(
                    f"case {idx}: solutions size {sols_arr.size} != {n_sols} * {dof}"
                )
            sols_bytes = sols_arr.tobytes()
        else:
            sols_bytes = b""
        parts.append(q_arr.tobytes())
        parts.append(tf_arr.tobytes())
        parts.append(struct.pack("<II", 1 if c.singular else 0, n_sols))
        parts.append(sols_bytes)
    return b"".join(parts)


def unpack_ik_test_data(blob: bytes) -> IKDataset:
    """Deserialize a ``DXIK`` binary blob into an :class:`IKDataset`."""
    if len(blob) < 12 or blob[:4] != MAGIC:
        raise ValueError("Invalid test_data.bin magic header (expected b'DXIK')")
    fmt_ver, ver_len = struct.unpack_from("<II", blob, 4)
    if fmt_ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported test_data.bin format version: {fmt_ver}")
    offset = 12
    ssik_version = blob[offset : offset + ver_len].decode("utf-8")
    offset += ver_len
    dof, n_cases, allow_ref, max_iters = struct.unpack_from("<IIII", blob, offset)
    offset += 16

    cases: List[IKCase] = []
    q_bytes = dof * 8
    tf_bytes = 16 * 8
    for _ in range(n_cases):
        q_fk = list(np.frombuffer(blob, dtype="<f8", count=dof, offset=offset).astype(float))
        offset += q_bytes
        tf = list(np.frombuffer(blob, dtype="<f8", count=16, offset=offset).astype(float))
        offset += tf_bytes
        singular_u32, n_sols = struct.unpack_from("<II", blob, offset)
        offset += 8
        if n_sols > 0:
            raw_sols = np.frombuffer(
                blob, dtype="<f8", count=n_sols * dof, offset=offset
            ).reshape(n_sols, dof)
            solutions = [list(map(float, row)) for row in raw_sols]
            offset += n_sols * dof * 8
        else:
            solutions = []
        cases.append(
            IKCase(
                q_fk=q_fk,
                tf=tf,
                solutions=solutions,
                singular=bool(singular_u32),
            )
        )

    if offset != len(blob):
        raise ValueError(
            f"Trailing bytes in test_data.bin: consumed {offset} of {len(blob)}"
        )

    return IKDataset(
        ssik_version=ssik_version,
        dof=dof,
        allow_refinement=bool(allow_ref),
        refinement_max_iters=int(max_iters),
        cases=cases,
    )


def load_arm_test_data(arm: str, repo_root: Optional[Path] = None) -> IKDataset:
    """Locate and load ``test_data.bin`` for *arm*."""
    root = repo_root or _REPO_ROOT
    base = arm[:-3] if arm.endswith("_ik") else arm
    driver_dir = resolve_arm_driver_dir(root, base)
    if driver_dir is None:
        raise FileNotFoundError(f"Could not locate driver directory for arm {base!r}")
    bin_path = driver_dir / "test_data.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing reference data file: {bin_path}")
    return unpack_ik_test_data(bin_path.read_bytes())


def write_ik_test_data(
    driver_dir: Path,
    dof: int,
    cases: Sequence[IKCase],
    ssik_version: Optional[str] = None,
    allow_refinement: bool = False,
    refinement_max_iters: int = 15,
) -> Path:
    """Write ``test_data.bin`` into *driver_dir* and return its path."""
    version = ssik_version or get_installed_ssik_version()
    driver_dir = Path(driver_dir)
    driver_dir.mkdir(parents=True, exist_ok=True)
    bin_path = driver_dir / "test_data.bin"

    blob = pack_ik_test_data(
        ssik_version=version,
        dof=dof,
        cases=cases,
        allow_refinement=allow_refinement,
        refinement_max_iters=refinement_max_iters,
    )
    bin_path.write_bytes(blob)
    return bin_path


def verify_all_arms_ssik_version(repo_root: Optional[Path] = None) -> List[str]:
    """Verify every known arm's ``test_data.bin`` matches ``pyproject.toml``.

    :returns: List of verified arm names.
    :raises RuntimeError: If any arm is missing ``test_data.bin`` or has a
        mismatched ``ssik_version``.
    """
    root = repo_root or _REPO_ROOT
    expected = get_locked_ssik_version(root)
    arms = list_known_arms(root)
    if not arms:
        raise RuntimeError(f"No arm drivers found under {root}")
    for arm in arms:
        dataset = load_arm_test_data(arm, root)
        if dataset.ssik_version != expected:
            raise RuntimeError(
                f"{arm}: test_data.bin ssik_version={dataset.ssik_version!r} "
                f"does not match pyproject.toml ({expected!r})"
            )
        if not dataset.cases:
            raise RuntimeError(f"{arm}: test_data.bin contains 0 cases")
    return arms


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that every arm's test_data.bin matches pyproject.toml.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the dexforge repository root.",
    )
    args = parser.parse_args(argv)
    if args.check:
        arms = verify_all_arms_ssik_version(args.repo_root)
        locked = get_locked_ssik_version(args.repo_root)
        print(
            f"[ik_test_data] Verified ssik_version=={locked} across "
            f"{len(arms)} arm(s): {', '.join(arms)}"
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
