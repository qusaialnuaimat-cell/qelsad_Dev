"""
QlSAD Libyan Formation Database
==================================
Regional stratigraphic database for Libyan basin formations.

Covers:
  - Sirte Basin (Palaeocene–Eocene carbonates, Cretaceous clastics)
  - Murzuq Basin (Palaeozoic clastics — Ordovician to Devonian)
  - Ghadames Basin (Silurian–Devonian clastics)
  - Cyrenaica Platform (Eocene–Miocene carbonates)

Each formation entry records:
  - Stratigraphic age and group
  - Lithology type (carbonate, clastic, evaporite, shale)
  - Reservoir / seal / source rock role
  - Typical depth range in the basin
  - Key petrophysical characteristics

Usage::

    from backend.services.geology.formations import FormationDatabase

    db = FormationDatabase()

    # Look up a formation
    f = db.get("ZELTEN")
    print(f.age, f.lithology, f.role)

    # List all Sirte Basin reservoir formations
    reservoirs = db.list_reservoirs("SIRTE")

    # Identify formation from depth
    candidates = db.identify_from_depth(2500, basin="SIRTE")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class LithologyType(str, Enum):
    CARBONATE = "carbonate"
    CLASTIC = "clastic"
    SHALE = "shale"
    EVAPORITE = "evaporite"
    MIXED = "mixed"


class FormationRole(str, Enum):
    RESERVOIR = "reservoir"
    SEAL = "seal"
    SOURCE = "source"
    AQUIFER = "aquifer"
    TIGHT = "tight"
    UNKNOWN = "unknown"


class GeologicalEra(str, Enum):
    CENOZOIC = "Cenozoic"
    MESOZOIC = "Mesozoic"
    PALAEOZOIC = "Palaeozoic"


# ---------------------------------------------------------------------------
# Formation record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Formation:
    """A single formation entry in the Libyan stratigraphic database."""
    name: str                          # Primary name
    basin: str                         # SIRTE | MURZUQ | GHADAMES | CYRENAICA
    group: str                         # Stratigraphic group
    age: str                           # e.g. "Late Cretaceous", "Eocene"
    era: GeologicalEra
    lithology: LithologyType
    role: FormationRole
    depth_range_m: tuple[float, float]  # Typical top, base depth range in basin
    aliases: tuple[str, ...] = ()       # Alternative names
    gr_range_api: tuple[float, float] = (0.0, 300.0)   # Typical GR range
    rhob_range: tuple[float, float] = (2.0, 2.95)       # Typical RHOB
    rt_range: tuple[float, float] = (0.5, 10_000.0)     # Typical Rt
    porosity_range: tuple[float, float] = (0.0, 0.35)   # Typical PHIE range
    notes: str = ""


# ---------------------------------------------------------------------------
# Sirte Basin formations
# ---------------------------------------------------------------------------

_SIRTE_FORMATIONS: list[Formation] = [
    Formation(
        name="ZELTEN",
        basin="SIRTE",
        group="Zelten",
        age="Early Eocene",
        era=GeologicalEra.CENOZOIC,
        lithology=LithologyType.CARBONATE,
        role=FormationRole.RESERVOIR,
        depth_range_m=(1200.0, 2800.0),
        aliases=("INTISAR", "AUGILA", "NAFOORA", "HOFRA"),
        gr_range_api=(5.0, 30.0),
        rhob_range=(2.10, 2.70),
        rt_range=(5.0, 5000.0),
        porosity_range=(0.05, 0.35),
        notes=(
            "Primary carbonate reservoir of the Sirte Basin. "
            "Shoal and reef-bank facies. Zelten, Intisar A/D, and Augila-Nafoora fields."
        ),
    ),
    Formation(
        name="HEIRA",
        basin="SIRTE",
        group="Heira",
        age="Middle Eocene",
        era=GeologicalEra.CENOZOIC,
        lithology=LithologyType.SHALE,
        role=FormationRole.SEAL,
        depth_range_m=(900.0, 2400.0),
        aliases=("HEIRA_SHALE",),
        gr_range_api=(80.0, 180.0),
        rhob_range=(2.40, 2.70),
        rt_range=(0.5, 5.0),
        porosity_range=(0.01, 0.08),
        notes="Primary regional seal above the Zelten carbonates.",
    ),
    Formation(
        name="BEDA",
        basin="SIRTE",
        group="Beda",
        age="Late Cretaceous – Palaeocene",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.CARBONATE,
        role=FormationRole.RESERVOIR,
        depth_range_m=(2000.0, 4000.0),
        aliases=("BEDA_CARBONATE",),
        gr_range_api=(5.0, 35.0),
        rhob_range=(2.15, 2.72),
        rt_range=(2.0, 3000.0),
        porosity_range=(0.04, 0.22),
        notes="Upper Cretaceous carbonate, fractured in basin margin settings.",
    ),
    Formation(
        name="WAHA",
        basin="SIRTE",
        group="Waha",
        age="Late Cretaceous",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.CARBONATE,
        role=FormationRole.RESERVOIR,
        depth_range_m=(1800.0, 3500.0),
        aliases=("HOFRA_WAHA",),
        gr_range_api=(8.0, 40.0),
        rhob_range=(2.20, 2.71),
        rt_range=(3.0, 2000.0),
        porosity_range=(0.04, 0.20),
        notes="Waha field limestone; productive in Waha, Hofra, Samah areas.",
    ),
    Formation(
        name="DAHRA",
        basin="SIRTE",
        group="Dahra",
        age="Campanian – Maastrichtian",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.CARBONATE,
        role=FormationRole.RESERVOIR,
        depth_range_m=(2200.0, 3800.0),
        aliases=(),
        gr_range_api=(10.0, 45.0),
        rhob_range=(2.25, 2.71),
        rt_range=(2.0, 1500.0),
        porosity_range=(0.03, 0.18),
        notes="Dahra formation chalk/limestone, locally important reservoir.",
    ),
    Formation(
        name="KHALIFA",
        basin="SIRTE",
        group="Khalifa",
        age="Turonian – Coniacian",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.SHALE,
        role=FormationRole.SEAL,
        depth_range_m=(2500.0, 4200.0),
        aliases=("KHALIFA_SHALE",),
        gr_range_api=(60.0, 150.0),
        notes="Intra-Cretaceous shale seal between Beda and deeper reservoirs.",
    ),
    Formation(
        name="GAHA",
        basin="SIRTE",
        group="Sirte Shale",
        age="Coniacian – Santonian",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.SHALE,
        role=FormationRole.SOURCE,
        depth_range_m=(3000.0, 5000.0),
        aliases=("GAHA_MEMBER",),
        gr_range_api=(80.0, 200.0),
        notes="Major Cretaceous source rock of the Sirte Basin.",
    ),
    Formation(
        name="NUBIAN",
        basin="SIRTE",
        group="Nubian",
        age="Cretaceous (Aptian – Albian)",
        era=GeologicalEra.MESOZOIC,
        lithology=LithologyType.CLASTIC,
        role=FormationRole.RESERVOIR,
        depth_range_m=(3500.0, 6000.0),
        aliases=("NUBIAN_SANDSTONE", "SARIR"),
        gr_range_api=(10.0, 80.0),
        rhob_range=(2.15, 2.65),
        rt_range=(5.0, 10_000.0),
        porosity_range=(0.08, 0.30),
        notes=(
            "Deep Cretaceous sandstone; major reservoir at Sarir and Messla fields. "
            "High porosity–permeability, often over-pressured."
        ),
    ),
]

# ---------------------------------------------------------------------------
# Murzuq Basin formations
# ---------------------------------------------------------------------------

_MURZUQ_FORMATIONS: list[Formation] = [
    Formation(
        name="MAMUNIYAT",
        basin="MURZUQ",
        group="Upper Palaeozoic",
        age="Carboniferous",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.CLASTIC,
        role=FormationRole.RESERVOIR,
        depth_range_m=(1800.0, 3500.0),
        aliases=("MAMUNIYAT_SS",),
        gr_range_api=(15.0, 90.0),
        rhob_range=(2.15, 2.65),
        rt_range=(10.0, 10_000.0),
        porosity_range=(0.08, 0.28),
        notes=(
            "Primary clastic reservoir of the Murzuq Basin. "
            "NC115, El Feel, Elephant fields."
        ),
    ),
    Formation(
        name="AKAKUS",
        basin="MURZUQ",
        group="Upper Silurian – Lower Devonian",
        age="Silurian – Devonian",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.CLASTIC,
        role=FormationRole.RESERVOIR,
        depth_range_m=(2500.0, 4000.0),
        aliases=("AKAKUS_SS",),
        gr_range_api=(20.0, 100.0),
        rhob_range=(2.20, 2.65),
        rt_range=(5.0, 5000.0),
        porosity_range=(0.05, 0.22),
        notes="Secondary clastic reservoir below Mamuniyat.",
    ),
    Formation(
        name="TANEZZUFT",
        basin="MURZUQ",
        group="Lower Silurian",
        age="Llandoverian – Wenlockian",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.SHALE,
        role=FormationRole.SEAL,
        depth_range_m=(3000.0, 4500.0),
        aliases=("TANEZZUFT_SHALE",),
        gr_range_api=(100.0, 280.0),
        notes="Hot shale — major regional seal and source rock across North Africa.",
    ),
    Formation(
        name="MELEZ_CHOGRANE",
        basin="MURZUQ",
        group="Devonian",
        age="Middle Devonian",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.CLASTIC,
        role=FormationRole.RESERVOIR,
        depth_range_m=(3500.0, 5000.0),
        aliases=("MELEZ",),
        gr_range_api=(15.0, 80.0),
        porosity_range=(0.05, 0.18),
        notes="Tight Devonian clastic, potential deeper play.",
    ),
]

# ---------------------------------------------------------------------------
# Ghadames Basin formations
# ---------------------------------------------------------------------------

_GHADAMES_FORMATIONS: list[Formation] = [
    Formation(
        name="ACACUS",
        basin="GHADAMES",
        group="Upper Silurian – Devonian",
        age="Late Silurian – Early Devonian",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.CLASTIC,
        role=FormationRole.RESERVOIR,
        depth_range_m=(2000.0, 3800.0),
        aliases=("AKAKUS_GHADAMES",),
        gr_range_api=(15.0, 95.0),
        porosity_range=(0.06, 0.20),
        notes="Primary reservoir of Ghadames Basin (NC186, Sirt fields in Libya).",
    ),
    Formation(
        name="TANEZZUFT_GHADAMES",
        basin="GHADAMES",
        group="Lower Silurian",
        age="Llandoverian",
        era=GeologicalEra.PALAEOZOIC,
        lithology=LithologyType.SHALE,
        role=FormationRole.SOURCE,
        depth_range_m=(2800.0, 4500.0),
        aliases=("TANEZZUFT",),
        gr_range_api=(120.0, 300.0),
        notes="Hot Silurian shale, primary source rock for Ghadames play.",
    ),
]

# ---------------------------------------------------------------------------
# Combined lookup
# ---------------------------------------------------------------------------

_ALL_FORMATIONS: list[Formation] = (
    _SIRTE_FORMATIONS + _MURZUQ_FORMATIONS + _GHADAMES_FORMATIONS
)


class FormationDatabase:
    """
    In-memory lookup for Libyan stratigraphic formations.

    Thread-safe for read operations. Stateless — create once and reuse.
    """

    def __init__(self) -> None:
        self._by_name: dict[str, Formation] = {}
        for f in _ALL_FORMATIONS:
            self._by_name[f.name.upper()] = f
            for alias in f.aliases:
                self._by_name[alias.upper()] = f

    def get(self, name: str) -> Formation | None:
        """Return a ``Formation`` by name or alias (case-insensitive)."""
        return self._by_name.get(name.upper())

    def list_all(self, basin: str | None = None) -> list[Formation]:
        """Return all unique formations, optionally filtered by basin."""
        seen: set[str] = set()
        result: list[Formation] = []
        for f in _ALL_FORMATIONS:
            if f.name in seen:
                continue
            if basin and f.basin.upper() != basin.upper():
                continue
            result.append(f)
            seen.add(f.name)
        return result

    def list_reservoirs(self, basin: str | None = None) -> list[Formation]:
        """Return only formations with reservoir role."""
        return [f for f in self.list_all(basin=basin) if f.role == FormationRole.RESERVOIR]

    def list_seals(self, basin: str | None = None) -> list[Formation]:
        """Return only formations with seal role."""
        return [f for f in self.list_all(basin=basin) if f.role == FormationRole.SEAL]

    def identify_from_depth(
        self,
        depth_m: float,
        basin: str = "SIRTE",
    ) -> list[Formation]:
        """
        Return formations whose typical depth range includes the given depth.

        Results are sorted by how close the depth is to the formation's midpoint.
        """
        candidates: list[tuple[float, Formation]] = []
        for f in self.list_all(basin=basin):
            lo, hi = f.depth_range_m
            if lo <= depth_m <= hi:
                midpoint = (lo + hi) / 2.0
                candidates.append((abs(depth_m - midpoint), f))
        return [f for _, f in sorted(candidates, key=lambda x: x[0])]

    def to_dict_list(self, basin: str | None = None) -> list[dict[str, Any]]:
        """Return all formations as a list of serialisable dicts."""
        return [
            {
                "name": f.name,
                "basin": f.basin,
                "group": f.group,
                "age": f.age,
                "era": f.era.value,
                "lithology": f.lithology.value,
                "role": f.role.value,
                "depth_range_m": list(f.depth_range_m),
                "aliases": list(f.aliases),
                "notes": f.notes,
            }
            for f in self.list_all(basin=basin)
        ]
