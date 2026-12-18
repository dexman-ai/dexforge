#!/usr/bin/env python3
"""Fetch display meshes for ``tools/visualize_ik.py`` from the arm makers' own descriptions.

For each arm, downloads the meshes of the links the viewer draws (base to the IK
chain's last link, plus the gripper or hand fixed past it) from the OEM's description
at a pinned commit, converts them to binary STL (``trimesh``), decimates them
(quadric error, ``fast-simplification``) to the fewest triangles, from ``MIN_FACES``
doubling, that stay within ``TOL`` of the original surface, and writes
the ``meshes/`` folder of the arm's driver (beside its URDF), with the upstream ``LICENSE`` and a ``README.md``. The output file names are the mesh stems the arm's
URDF references (so ``visualize_ik`` finds them), or the link name when the URDF has
no mesh elements (``rizon4``). All of these meshes have a zero origin in the URDF, so
they are written in the link frame unchanged.

    pip install trimesh fast-simplification scipy
    python tools/fetch_arm_meshes.py            # all arms
    python tools/fetch_arm_meshes.py piper z1   # some

Arms meshed elsewhere: ``ur5``/``ur3e`` (``import_ur_description.py``), ``so101``
(``import_so101_description.py``).
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# arm name -> driver folder; its meshes go in ``meshes/`` beside the arm's URDF
DRIVER_DIRS = {
    "piper": "repos/dexforge-agilex/rust/src/drivers/piper",
    "franka_panda": "repos/dexforge-franka/rust/src/drivers/franka_panda",
    "rizon4": "repos/dexforge-flexiv/rust/src/drivers/rizon4",
    "rizon10": "repos/dexforge-flexiv/rust/src/drivers/rizon10",
    "xarm7": "repos/dexforge-ufactory/rust/src/drivers/xarm7",
    "z1": "repos/dexforge-unitree/rust/src/drivers/z1",
}
MIN_FACES = 2000
TOL = 1e-3  # m: allowed surface deviation beyond the sampling noise
_SAMPLES = 20000


@dataclass(frozen=True)
class Source:
    oem: str
    repo: str
    commit: str
    license_path: str
    spdx: str
    files: dict  # output stem -> path in the repo
    note: str = ""
    scaled: frozenset = frozenset()  # stems the URDF scales; their raw size is not metres


def _seq(fmt: str, names) -> dict:
    return {n: fmt.format(n) for n in names}


ARMS = {
    "piper": Source(
        "AgileX Robotics", "agilexrobotics/Piper_ros", "ac41fcbcdda598f01b51cf6175ed9a24d0dacadc",
        "LICENSE", "MIT",
        _seq("src/piper_description/meshes/{}.STL",
             ["base_link"] + [f"link{i}" for i in range(1, 9)] + ["gripper_base"]),
        "`gripper_base` and the fingers `link7`/`link8` are the gripper fixed past `link6`.",
    ),
    "franka_panda": Source(
        "Franka Robotics", "Gepetto/example-robot-data", "6249cab1cdffa4fadb9a53dda964a50d79c5eaaf",
        "robots/panda_description/LICENSE", "Apache-2.0",
        _seq("robots/panda_description/meshes/collision/{}.stl",
             [f"link{i}" for i in range(8)] + ["hand", "finger"]),
        "These are Franka's franka_description meshes as packaged by example-robot-data, the "
        "description `franka_panda.urdf` was generated from. The collision meshes are used "
        "(the visual ones are COLLADA); `hand` and `finger` are the gripper past `ee_link`.",
    ),
    "rizon4": Source(
        "Flexiv", "flexivrobotics/flexiv_description", "4345ffdffafdd09444564be620d6a577abf906f8",
        "LICENSE", "Apache-2.0",
        {"base_link": "meshes/Rizon4/visual/link0.obj",
         **_seq("meshes/Rizon4/visual/{}.obj", [f"link{i}" for i in range(1, 8)])},
        "`rizon4.urdf` has no mesh elements, so the files are named after the links "
        "(`base_link` is upstream `link0`).",
    ),
    "rizon10": Source(
        "Flexiv", "flexivrobotics/flexiv_description", "4345ffdffafdd09444564be620d6a577abf906f8",
        "LICENSE", "Apache-2.0",
        {**_seq("meshes/Rizon10/visual/{}.obj", [f"link{i}" for i in range(8)]),
         "ring": "meshes/Rizon10/visual/ring.obj"},
        "The visual meshes are used: the collision meshes are coarse hulls. `ring` is the "
        "unit ring that `rizon10.urdf` scales per joint.",
        scaled=frozenset({"ring"}),
    ),
    "xarm7": Source(
        "UFACTORY", "xArm-Developer/xarm_ros", "64ee0e91d4f2cc38b69c6650f0328d7fc7e494af",
        "LICENSE", "BSD-3-Clause",
        {"base": "xarm_description/meshes/xarm7/visual/link_base.stl",
         **{f"link_{i}": f"xarm_description/meshes/xarm7/visual/link{i}.stl" for i in range(1, 7)},
         "link7": "xarm_description/meshes/xarm7/visual/link7.stl"},
        "Upstream renamed `base.STL`/`link_<i>.STL` (the names in `xarm7.urdf`) to "
        "`link_base.stl`/`link<i>.stl` in 97f7c85e79 without changing their content.",
    ),
    "z1": Source(
        "Unitree Robotics", "unitreerobotics/unitree_ros", "42af0795621533717003885bdcbe1c88266a1ce4",
        "LICENSE", "BSD-3-Clause",
        _seq("robots/z1_description/meshes/collision/{}.STL", [f"z1_Link0{i}" for i in range(7)]),
        "The collision STLs are used: they are the same detailed parts as the visual `.dae` "
        "files, without needing a COLLADA reader.",
    ),
}


def _raw(src: Source, path: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{src.repo}/{src.commit}/{path}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dexforge"})) as r:
        return r.read()


def _deviation(a, b, seed: int = 0) -> float:
    """Symmetric surface distance of two meshes (m): the 99th percentile of the nearest-sample
    distances between surface samples of each (so a lost part shows, sampling noise stays small)."""
    from scipy.spatial import cKDTree
    import trimesh

    pa, _ = trimesh.sample.sample_surface(a, _SAMPLES, seed=seed)
    pb, _ = trimesh.sample.sample_surface(b, _SAMPLES, seed=seed + 1)
    return float(max(np.percentile(cKDTree(pb).query(pa)[0], 99), np.percentile(cKDTree(pa).query(pb)[0], 99)))


def _simplify(mesh):
    """The coarsest quadric-error decimation (``MIN_FACES``, doubling) within ``TOL`` of `mesh`
    beyond sampling noise, or `mesh` itself if none saves half its triangles. Returns the mesh
    and its deviation (m)."""
    merged = mesh.copy()
    merged.merge_vertices()  # STL repeats each vertex per triangle; the decimator needs shared ones
    noise = _deviation(mesh, mesh, seed=2)
    faces = MIN_FACES
    while faces <= len(merged.faces) // 2:
        out = merged.simplify_quadric_decimation(face_count=faces)
        out.remove_unreferenced_vertices()
        dev = _deviation(mesh, out)
        if dev <= noise + TOL:
            return out, dev
        faces *= 2
    return mesh, 0.0


def fetch(name: str, src: Source) -> None:
    import trimesh

    out_dir = REPO / DRIVER_DIRS[name] / "meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.stl"):
        old.unlink()
    rows = []
    for stem, path in src.files.items():
        ext = Path(path).suffix.lower().lstrip(".")
        mesh = trimesh.load(io.BytesIO(_raw(src, path)), file_type=ext, force="mesh", process=False)
        size = float(np.max(mesh.extents))
        if stem not in src.scaled and not 0.02 < size < 1.0:
            raise SystemExit(f"{name}/{path}: extent {size:.3g}, not metres?")
        n_in = len(mesh.faces)
        mesh, dev = _simplify(mesh)
        mesh.export(out_dir / f"{stem}.stl", file_type="stl")
        rows.append((stem, path, n_in, len(mesh.faces), dev))
        print(f"  {name}/{stem}.stl  {n_in} -> {len(mesh.faces)} faces, deviation {dev * 1e3:.1f} mm")
    (out_dir / "LICENSE").write_bytes(_raw(src, src.license_path))
    files = "\n".join(f"| `{s}.stl` | `{p}` | {a} | {b} | {d * 1e3:.1f} |" for s, p, a, b, d in rows)
    (out_dir / "README.md").write_text(
        f"# {name} meshes\n\n"
        f"Link meshes of the {src.oem} `{name}` from the OEM's description "
        f"[{src.repo}](https://github.com/{src.repo}) at commit `{src.commit}`, "
        f"license {src.spdx} (see `LICENSE`).\n\n"
        f"Written by `tools/fetch_arm_meshes.py`: converted to binary STL and decimated (quadric error) "
        f"to the fewest triangles, from {MIN_FACES} doubling, within {TOL * 1e3:g} mm of the original "
        f"surface beyond sampling noise (deviation: 99th percentile of surface-sample distances; "
        f"0 = unmodified). Only the links `tools/visualize_ik.py` draws (base to the IK chain's "
        f"last link and the gripper fixed past it) are included."
        f"{' ' + src.note if src.note else ''}\n\n"
        f"| File | Upstream | Triangles in | Triangles out | Deviation (mm) |\n|---|---|---|---|---|\n{files}\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arms", nargs="*", help=f"arms to fetch (default: all of {', '.join(ARMS)})")
    arms = ap.parse_args().arms or list(ARMS)
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        ap.error(f"unknown arm(s) {unknown}; known: {list(ARMS)}")
    for name in arms:
        print(f"{name}: {ARMS[name].repo}@{ARMS[name].commit[:10]}")
        fetch(name, ARMS[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
