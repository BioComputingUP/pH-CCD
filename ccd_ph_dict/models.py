"""
Data-class definitions shared across the package.
These containers carry the raw CCD data and intermediate results between pipeline stages.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

from rdkit import Chem


@dataclasses.dataclass
class CCDAtom:
    """Single atom record parsed from the CCD CIF."""

    atom_id: str
    element: str
    charge: Optional[int]
    model_xyz: Optional[Tuple[float, float, float]] = None # fallback if ideal coordinates are unavailable
    ideal_xyz: Optional[Tuple[float, float, float]] = None # preferred when available
    stereo_config: Optional[str] = None


@dataclasses.dataclass
class CCDBond:
    """Single bond record parsed from the CCD CIF."""

    atom_id_1: str
    atom_id_2: str
    order: str
    aromatic_flag: Optional[bool] = None
    stereo_config: Optional[str] = None


@dataclasses.dataclass
class CCDCompound:
    """Complete CCD compound with its atoms and bonds."""

    ccd_id: str
    atoms: Dict[str, CCDAtom] # keyed by CCD atom name
    bonds: List[CCDBond]
    canonical_smiles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.ccd_id = str(self.ccd_id or "").strip().upper()


@dataclasses.dataclass
class ConformerPick:
    """3-D conformer selected for a particular protonation state."""

    molH: Chem.Mol   # molecule with explicit H and an embedded conformer
    method: str      # e.g. 'ETKDGv3_single', 'ccd_template_transfer', or 'rdkit_template_transfer'
    seed: int
