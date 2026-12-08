"""Which arms the simulator can run.

The simulator knows no arm. Each vendor describes its own in ``sim/arms.json``::

    {"<name>": {"module": "<bindings module>", "urdf": "<path, relative to this file>",
                "ee_link": "<link>", "home": [one value per joint]}}

Optional per arm: ``wn`` (tracking natural frequency, rad/s), ``full_mass`` (computed torque with the
full mass matrix), ``ik_tolerance`` ([metres, radians], for arms that cannot reach every pose) and
``camera`` ([[look-at], distance, azimuth, elevation] for ``--render``).

The files are looked for in ``$DEXFORGE_SIM_PATH`` (folders or files), in ``./sim`` (running from a
vendor repository), and in ``repos/*/sim`` of a dexforge checkout.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class ArmSpec:
    name: str
    module: str
    urdf: Path
    ee_link: str
    home: Sequence[float]
    wn: float = 30.0
    full_mass: bool = False
    ik_tolerance: Optional[Sequence[float]] = None
    camera: Sequence = ((0.0, 0.0, 0.4), 2.2, 135, -20)


def _files() -> List[Path]:
    found: List[Path] = []
    for entry in os.environ.get("DEXFORGE_SIM_PATH", "").split(os.pathsep):
        if entry:
            path = Path(entry)
            path = path / "arms.json" if path.is_dir() else path
            if not path.is_file():
                raise FileNotFoundError(f"DEXFORGE_SIM_PATH: no arm description at {path}")
            found.append(path)
    found.append(Path.cwd() / "sim" / "arms.json")
    found.extend(sorted(Path(__file__).resolve().parents[1].glob("repos/*/sim/arms.json")))
    return list(dict.fromkeys(p.resolve() for p in found if p.is_file()))


def load() -> Dict[str, ArmSpec]:
    """Every described arm, by name."""
    arms: Dict[str, ArmSpec] = {}
    for file in _files():
        for name, entry in json.loads(file.read_text(encoding="utf-8")).items():
            if name in arms:
                raise ValueError(f"arm {name!r} is described twice, the second time in {file}")
            fields = dict(entry, urdf=(file.parent / entry["urdf"]).resolve())
            arms[name] = ArmSpec(name=name, **fields)
    return arms
