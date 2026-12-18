"""Shared codegen helpers for the Flexiv Rizon (Rizon4 / Rizon10) IK ports.

This file, ``generate_code.py`` and ``generate_test_data.py`` live once, in
``drivers/rizon_codegen/`` (next to ``rizon_common.rs``), and generate every
Rizon arm. Each arm keeps only its ssik artifact in ``<arm>/codegen/``.

The Rizon arms are ``jointlock.seven_r`` (tier 1) 7R arms: locking joint
``_LOCK_IDX`` (= 2, **no chain reversal**) collapses each arm to a series of
6R sub-chains, one per lock sample. Each 6R sub-chain is solved with the
deterministic **Raghavan-Roth** kernel that already backs the Piper driver
(``ssik.solvers.ikgeo._raghavan_roth`` / ``ssik_core::rr_*`` on the Rust side).

This module composes the per-sample RR derivation with the *same* build-time
codegen ssik uses for its tier-2 artifacts
(``ssik.codegen._compose.general_6r``), then re-emits the per-sample
``_build_pq_matrices`` body and DH/RR-meta constants as Rust. The PQ builders
keep the reference's floating-point operation order, except that literal
rounding residue (``|c - round(c)| < 1e-12``, e.g. ``6.12e-17`` for
``cos(pi/2)``) is snapped to the exact integer and folded away, so solutions
match the Python reference to rounding rather than bit-for-bit.

Composing one 6R sub-chain costs ~45 s (sympy derivation + ``cse``), so the
16 compositions per arm are cached on disk under ``$TMPDIR`` keyed by the
sub-chain DH, making repeated regenerations cheap.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import re
import tempfile

import numpy as np

from ssik.codegen._compose import general_6r as _G6
from ssik.solvers.jointlock.seven_r import _lock_joint

# Arm name -> ssik prebuilt module name.
ARMS = {
    "rizon4": "ssik.prebuilt.rizon4_ik",
    "rizon10": "ssik.prebuilt.rizon10_ik",
}

DRIVERS_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
_CACHE_DIR = os.path.join(tempfile.gettempdir(), "rizon_compose_cache")


def load_ref(arm: str):
    return importlib.import_module(ARMS[arm])


def _sub_kb(ref, qlock: float):
    # Temporarily patch ssik's _line_line_perpendicular parallel projection sign
    # (`t2 = dot(p1 - p2, d2)` rather than `-dot(p1 - p2, d2)`) before calling
    # `_G6.compose(sub)` so parallel sub-chain axes (such as Rizon4 sample 8 at
    # `q_lock = 0.0`) produce an exact orthogonal DH frame where
    # `T_pre @ FK_DH(q + theta_offset) @ T_post == FK_POE(q)`.
    import ssik.kinematics.poe_to_dh as p2d

    def _fixed_line_line_perpendicular(p1, d1, p2, d2, *, parallel_tol=1e-9):
        cross = p2d._cross3(d1, d2)
        cross_norm = p2d._norm3(cross)
        if cross_norm < parallel_tol:
            delta = p1 - p2
            t2 = p2d._dot3(delta, d2)
            foot2 = p2 + t2 * d2
            return p1.copy(), foot2, True
        n2 = p2d._dot3(cross, cross)
        delta = p2 - p1
        t1 = p2d._dot3(p2d._cross3(delta, d2), cross) / n2
        t2 = p2d._dot3(p2d._cross3(delta, d1), cross) / n2
        return p1 + t1 * d1, p2 + t2 * d2, False

    p2d._line_line_perpendicular = _fixed_line_line_perpendicular
    return _lock_joint(ref._build_kb(), ref._LOCK_IDX, float(qlock))


def composed_source(ref, qlock: float) -> str:
    """Return the composed RR sub-chain source for ``qlock``.

    The composed source is cached on disk keyed by a hash of the sub-chain DH
    geometry so repeated runs avoid the ~45 s sympy derivation.
    """
    sub = _sub_kb(ref, qlock)
    # Hash the sub-chain's POE geometry for a stable cache key.
    h = hashlib.sha256()
    for j in sub.joints:
        h.update(np.asarray(j.axis, dtype=np.float64).tobytes())
        h.update(np.asarray(j.T_left, dtype=np.float64).tobytes())
        h.update(np.asarray(j.T_right, dtype=np.float64).tobytes())
    key = h.hexdigest()[:16]
    os.makedirs(_CACHE_DIR, exist_ok=True)
    cache = os.path.join(_CACHE_DIR, f"{key}.py")
    if os.path.exists(cache):
        with open(cache) as fh:
            return fh.read()
    src = _G6.compose(sub)
    with open(cache, "w") as fh:
        fh.write(src)
    return src


def composed_namespace(ref, qlock: float) -> dict:
    """Compose the RR sub-chain for ``qlock`` and exec it into a namespace."""
    src = composed_source(ref, qlock)
    key = hashlib.sha256(src.encode()).hexdigest()[:16]
    ns: dict = {"np": np}
    exec(compile(src, f"<composed {key}>", "exec"), ns)  # noqa: S102
    return ns


def lock_samples(ref) -> np.ndarray:
    return np.asarray(ref._LOCK_SAMPLES, dtype=np.float64)


# ---------------------------------------------------------------------------
# Rust literal helpers
# ---------------------------------------------------------------------------


def rfloat(x) -> str:
    if isinstance(x, bool):
        raise ValueError
    r = repr(float(x))
    if ("." not in r) and ("e" not in r) and ("E" not in r) and ("inf" not in r) and ("nan" not in r):
        r += ".0"
    return r


def rvec(a) -> str:
    return "[" + ", ".join(rfloat(x) for x in a) + "]"


def rmat4(m) -> str:
    m = np.asarray(m, dtype=np.float64)
    rows = ["[" + ", ".join(rfloat(x) for x in m[i]) + "]" for i in range(4)]
    return "[" + ", ".join(rows) + "]"


# ---------------------------------------------------------------------------
# PQ builder AST -> Rust (reference accumulation order, residue snapped)
# ---------------------------------------------------------------------------


def _name_map(nid: str) -> str:
    m = re.fullmatch(r"T_(\d+)", nid)
    if m:
        return f"t{m.group(1)}"
    m = re.fullmatch(r"_pq_x(\d+)", nid)
    if m:
        return f"pq_x{m.group(1)}"
    raise ValueError("unknown name " + nid)


# Tolerance for snapping a composed literal to the nearest integer. The sympy
# derivation carries floating-point residue such as ``6.12e-17`` for
# ``cos(pi/2)``; snapping it to an exact ``0`` (or ``1.0000000000000002`` to
# ``1``) and folding the result removes about half of every builder. Same
# tolerance as ``codegen/generate_dynamics.py``.
_SNAP_TOL = 1e-12


def _snap(value: float) -> float:
    rounded = float(round(value))
    return rounded if abs(value - rounded) < _SNAP_TOL else float(value)


# A folded value is either a ``float`` constant or a Rust expression ``str``.
def _code(v) -> str:
    if isinstance(v, str):
        return v
    return f"({rfloat(v)})" if v < 0 else rfloat(v)


def _neg(v):
    if isinstance(v, str):
        return f"(-{v})"
    return -v if v != 0.0 else 0.0


def _fold(node, consts: dict[str, float | str]):
    """Fold ``node`` to a ``float`` or a Rust expression string.

    Literals are snapped with :func:`_snap`; additions of ``0`` and products
    with ``0`` / ``±1`` are simplified away, and names bound in ``consts`` (to
    a constant or another name) are substituted.
    """
    if isinstance(node, ast.BinOp):
        op = node.op
        if isinstance(op, ast.Pow):
            assert isinstance(node.right, ast.Constant), ast.dump(node)
            e = node.right.value
            base = _fold(node.left, consts)
            if not isinstance(base, str):
                return _snap(base**e)
            if e == 2:
                return f"({base} * {base})"
            if e == 3:
                return f"({base} * {base} * {base})"
            raise ValueError("pow " + str(e))
        l = _fold(node.left, consts)
        r = _fold(node.right, consts)
        if not isinstance(l, str) and not isinstance(r, str):
            if isinstance(op, ast.Add):
                return _snap(l + r)
            if isinstance(op, ast.Sub):
                return _snap(l - r)
            if isinstance(op, ast.Mult):
                return _snap(l * r)
            if isinstance(op, ast.Div):
                return _snap(l / r)
            raise ValueError("op " + ast.dump(op))
        if isinstance(op, ast.Add):
            if l == 0.0:
                return r
            if r == 0.0:
                return l
            return f"({_code(l)} + {_code(r)})"
        if isinstance(op, ast.Sub):
            if r == 0.0:
                return l
            if l == 0.0:
                return _neg(r)
            return f"({_code(l)} - {_code(r)})"
        if isinstance(op, ast.Mult):
            if l == 0.0 or r == 0.0:
                return 0.0
            if l == 1.0:
                return r
            if r == 1.0:
                return l
            if l == -1.0:
                return _neg(r)
            if r == -1.0:
                return _neg(l)
            return f"({_code(l)} * {_code(r)})"
        if isinstance(op, ast.Div):
            if l == 0.0:
                return 0.0
            if r == 1.0:
                return l
            return f"({_code(l)} / {_code(r)})"
        raise ValueError("op " + ast.dump(op))
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return _neg(_fold(node.operand, consts))
        if isinstance(node.op, ast.UAdd):
            return _fold(node.operand, consts)
        raise ValueError
    if isinstance(node, ast.Constant):
        return _snap(node.value)
    if isinstance(node, ast.Name):
        name = _name_map(node.id)
        return consts.get(name, name)
    if isinstance(node, ast.Call):
        raise ValueError("unexpected call " + ast.dump(node))
    raise ValueError("node " + ast.dump(node))


_IDENT = re.compile(r"\b(?:pq_x|t)\d+\b")


def render_pq_builder(src: str, fn_name: str) -> str:
    """Render the composed ``_build_pq_matrices`` body as a Rust function.

    ``src`` is the full composed-module source text (the function cannot be
    recovered with ``inspect`` because it is produced via ``exec``). Literal
    residue is snapped and folded (see :func:`_fold`), and the lets and
    parameters left unused are dropped or underscored.
    """
    mod = ast.parse(src)
    fn = next(
        node
        for node in mod.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_pq_matrices"
    )

    consts: dict[str, float | str] = {}
    lets: list[tuple[str, str]] = []
    arrays: dict[str, list[list[str]]] = {}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                nid = tgt.id
                if nid.startswith("_pq_x"):
                    name = _name_map(nid)
                    value = _fold(stmt.value, consts)
                    if isinstance(value, str) and not _IDENT.fullmatch(value):
                        lets.append((name, value))
                    else:
                        # Constants and bare aliases (``1.0 * t3``) are inlined.
                        consts[name] = value
                elif nid in ("p_sin", "p_cos", "p_one", "q"):
                    call = stmt.value
                    lst = call.args[0]
                    rows = []
                    for row in lst.elts:
                        rows.append([_code(_fold(e, consts)) for e in row.elts])
                    arrays[nid] = rows
        elif isinstance(stmt, ast.Return):
            pass

    # Drop the lets that snapping left unreferenced.
    used = {m for rows in arrays.values() for row in rows for e in row for m in _IDENT.findall(e)}
    live: list[tuple[str, str]] = []
    for name, expr in reversed(lets):
        if name in used:
            live.append((name, expr))
            used.update(_IDENT.findall(expr))
    lets = live[::-1]

    def param(i: int) -> str:
        return f"t{i}: f64" if f"t{i}" in used else f"_t{i}: f64"

    out: list[str] = []
    out.append("#[allow(clippy::all)]")
    out.append("#[allow(unused_parens)]")
    out.append("#[allow(clippy::too_many_lines)]")
    out.append(f"pub(crate) fn {fn_name}(")
    out.append("    " + ", ".join(param(i) for i in range(6)) + ",")
    out.append("    " + ", ".join(param(i) for i in range(6, 12)) + ",")
    out.append(") -> ([[f64; 9]; 14], [[f64; 9]; 14], [[f64; 9]; 14], [[f64; 8]; 14]) {")
    for name, expr in lets:
        out.append(f"    let {name} = {expr};")

    def emit_array(name: str, rows: list[list[str]], ncol: int) -> None:
        out.append(f"    let {name}: [[f64; {ncol}]; 14] = [")
        for row in rows:
            assert len(row) == ncol, (name, len(row), ncol)
            out.append("        [" + ", ".join(row) + "],")
        out.append("    ];")

    emit_array("p_sin", arrays["p_sin"], 9)
    emit_array("p_cos", arrays["p_cos"], 9)
    emit_array("p_one", arrays["p_one"], 9)
    emit_array("q", arrays["q"], 8)
    out.append("    (p_sin, p_cos, p_one, q)")
    out.append("}")
    return "\n".join(out)
