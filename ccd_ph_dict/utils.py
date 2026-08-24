"""
General-purpose utility functions used throughout the package.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, Optional, Set
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from .constants import (
    AROMATIC_ORDERS,
    DELOCALIZED_ORDERS,
    ORDER_MAP,
    UNSUPPORTED_CCD_BOND_ORDERS,
)
from .models import CCDCompound


def env_flag_enabled(name: str) -> bool:
    """Return True when environment variable name is set to a truthy value."""
    val = os.environ.get(name, "")
    return val.strip().lower() in {"1", "true", "yes", "on"}


# HASHING / STATE IDs

def sha1_hex(s: str) -> str:
    """Return the 40-character hex SHA-1 digest of s (UTF-8 encoded)."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest() # 40 hexadecimal characters


def state_id_from_smiles(smiles_canonical: str) -> str:
    """Derive a deterministic state identifier from a canonical SMILES string."""
    return "state_" + sha1_hex(smiles_canonical)[:20]


def state_id_from_text(text: str) -> str:
    """Derive a deterministic state identifier from an arbitrary stable text key."""
    return "state_" + sha1_hex(text)[:20]


def rdkit_atom_name_for_export(
    atom: Chem.Atom,
    serial: int,
    overrides: Optional[Dict[int, str]] = None,
) -> str:
    """Return the normalized atom name used for mmCIF export and PyMOL lookup."""
    if overrides and atom.GetIdx() in overrides:
        return normalize_ccd_atom_name(overrides[atom.GetIdx()])
    if atom.HasProp("ccd_name"):
        return normalize_ccd_atom_name(atom.GetProp("ccd_name"))
    return normalize_ccd_atom_name(f"{atom.GetSymbol()}X{serial}")


def strip_wrapping_quotes(s: str) -> str:
    """
    Strip exactly one layer of matching outer quotes while preserving any
    apostrophes that sit inside the string (e.g. "HO2'" → HO2').
    """
    t = (s or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in {"'", '"'}:
        return t[1:-1]
    return t


def normalize_ccd_atom_name(name: str) -> str:
    """
    Canonical CCD atom-id normalisation.
    Removes only accidental outer quotes while preserving intentional
    apostrophes inside atom names such as H2' or H2''.
    """
    return strip_wrapping_quotes(name)


def normalize_requested_ccd_id(raw: str) -> str:
    """Normalise a CLI --ids token into a CCD-style upper-case identifier."""
    t = strip_wrapping_quotes(raw or "")
    return t.strip().strip(",;").upper()


def normalize_element_symbol(raw: str) -> str:
    """
    Normalise an element symbol from a CIF field.
    Special cases: D/T → H (deuterium/tritium), X → * (unknown/wildcard).
    """
    s = (raw or "").strip()
    if not s:
        return ""
    up = s.upper()
    if up in {"D", "T"}:
        return "H"
    if up == "X":
        return "*"
    if len(up) == 1:
        return up
    return up[0] + up[1:].lower()


def is_hydrogen_symbol(raw: str) -> bool:
    #True for H, D and T
    return normalize_element_symbol(raw) == "H"


# COMPOUND CLASSIFICATION

def count_heavy_atoms(comp: CCDCompound) -> int:
    """Return the number of non-hydrogen, non-wildcard atoms in comp."""
    count = 0
    for atom in comp.atoms.values():
        norm = normalize_element_symbol(atom.element)
        if not norm or norm in {"H", "*"}:
            continue
        count += 1
    return count


def valid_ccd_coordinate_atom_ids(comp: CCDCompound) -> list[str]:
    """Return atom IDs that can participate in CCD coordinate-frame selection (they have a real element symbol)"""
    return [
        atom_id
        for atom_id, atom in comp.atoms.items()
        if normalize_element_symbol(atom.element) not in {"", "*"}
    ]


def selected_ccd_coordinate_attr(comp: CCDCompound) -> str:
    """
    Choose one CCD coordinate frame without mixing model and ideal coordinates.
    Ideal coordinates are preferred when complete; model coordinates are used
    when ideal is incomplete but model is complete.  If neither frame is
    complete, choose the frame with broader atom coverage.
    """
    valid_atom_ids = valid_ccd_coordinate_atom_ids(comp)
    model_complete = bool(valid_atom_ids) and all(
        comp.atoms[atom_id].model_xyz is not None for atom_id in valid_atom_ids
    )
    ideal_complete = bool(valid_atom_ids) and all(
        comp.atoms[atom_id].ideal_xyz is not None for atom_id in valid_atom_ids
    )

    if ideal_complete:
        return "ideal_xyz"
    if model_complete:
        return "model_xyz"

    model_count = sum(
        1 for atom_id in valid_atom_ids if comp.atoms[atom_id].model_xyz is not None
    )
    ideal_count = sum(
        1 for atom_id in valid_atom_ids if comp.atoms[atom_id].ideal_xyz is not None
    )
    return "ideal_xyz" if ideal_count >= model_count else "model_xyz"


# BOND TYPE RESOLUTION

class UnsupportedCCDBondOrderError(ValueError):
    """Raised for valid CCD bond orders without an RDKit covalent equivalent."""


def ccd_bond_type(order_tok: str, aromatic_flag: Optional[bool]) -> BondType:
    """Convert a CCD bond-order token from CCD to the corresponding RDKit BondType."""
    if order_tok in AROMATIC_ORDERS:
        return BondType.AROMATIC
    if order_tok in DELOCALIZED_ORDERS:
        if aromatic_flag is True:
            return BondType.AROMATIC
        return BondType.ONEANDAHALF if hasattr(BondType, "ONEANDAHALF") else BondType.SINGLE
    if order_tok in UNSUPPORTED_CCD_BOND_ORDERS:
        raise UnsupportedCCDBondOrderError(order_tok)
    bt = ORDER_MAP.get(order_tok)
    if bt is None:
        raise KeyError(order_tok)
    return bt


# SKIP-LIST LOADING

def load_skiplist(path: Optional[str]) -> Set[str]:
    """Load a set of CCD IDs to skip from a plain-text file (one ID per line)."""
    if not path or not os.path.exists(path):
        return set()
    out: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t and not t.startswith("#"):
                out.add(t.upper())
    return out
