"""
3D conformer generation and RDKit-based geometry measurement.
"""

from __future__ import annotations

import re
from math import isfinite
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdMolTransforms

from .models import ConformerPick
from .utils import normalize_ccd_atom_name


# CONFORMER EMBEDDING

def embed_single_conformer(mol: Chem.Mol, seed: int) -> Optional[ConformerPick]:
    """
    Generate one deterministic 3D conformer using ETKDGv3.
    Returns a ConformerPick on success, None when embedding fails.
    """
    with rdBase.BlockLogs():
        try:
            molH = Chem.AddHs(mol, addCoords=False)
        except Exception:
            return None

        params = rdDistGeom.ETKDGv3()
        params.randomSeed = int(seed)

        try:
            cid = rdDistGeom.EmbedMolecule(molH, params)
        except Exception:
            return None

    if cid < 0:
        return None

    return ConformerPick(molH=molH, method="ETKDGv3_single", seed=int(seed))


# CCD HYDROGEN NAMING

def ccd_like_h_base(heavy_ccd: str) -> str:
    # E.g.: ccd_like_h_base("N7") -> "H7"
    #       ccd_like_h_base("CA") -> "HCA"
    m = re.search(r"(\d+)$", heavy_ccd)
    return f"H{m.group(1)}" if m else f"H{heavy_ccd}"


def next_unique_ccd_atom_name(base: str, used: Set[str], forbidden: Set[str]) -> str:
    def is_available(name: str) -> bool:
        return name not in used and name not in forbidden

    if is_available(base):
        return base

    base_ends_with_digit = bool(base) and base[-1].isdigit()

    if base_ends_with_digit:
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            cand = f"{base}{ch}"
            if is_available(cand):
                return cand
    i = 1
    while True:
        cand = f"{base}{i}"
        if is_available(cand):
            return cand
        i += 1


def build_ccd_heavy_to_hnames(mol_ccd: Chem.Mol) -> Dict[str, List[str]]:
    """
    Build a mapping from each heavy-atom CCD name to the sorted list of
    CCD hydrogen names bonded to it.
    Used when assigning CCD-style names to hydrogen atoms in protonated states.
    """
    heavy_to_h: Dict[str, List[str]] = {}
    for a in mol_ccd.GetAtoms():
        if a.GetAtomicNum() != 1 or not a.HasProp("ccd_name"):
            continue
        hname = normalize_ccd_atom_name(a.GetProp("ccd_name"))
        neighbors = _heavy_neighbors(a)
        if not neighbors or not neighbors[0].HasProp("ccd_name"):
            continue
        hv_name = normalize_ccd_atom_name(neighbors[0].GetProp("ccd_name"))
        heavy_to_h.setdefault(hv_name, []).append(hname)
    for k in heavy_to_h:
        heavy_to_h[k].sort()
    return heavy_to_h


def assign_h_names_ccd_style(
    molH: Chem.Mol,
    ccd_heavy_to_hnames: Dict[str, List[str]],
    forbidden_ids: Set[str],
) -> Dict[int, Tuple[str, str]]:
    """
    Assign CCD-style names to every hydrogen in molH.
    Names are drawn from ccd_heavy_to_hnames (the pool from the CCD template)
    when possible; otherwise a synthetic name is generated that does not collide
    with any CCD atom ID in forbidden_ids.
    Returns {h_atom_index: (name, source)} where *source* is either "ccd" or "synthetic".
    """
    # Group H indices by their heavy-atom parent.
    heavy_to_hidxs: Dict[int, List[int]] = {}
    hydrogens_without_heavy_parent: List[int] = []
    for a in molH.GetAtoms():
        if a.GetAtomicNum() != 1:
            continue
        neighbors = _heavy_neighbors(a)
        if neighbors:
            heavy_to_hidxs.setdefault(neighbors[0].GetIdx(), []).append(a.GetIdx())
        else:
            hydrogens_without_heavy_parent.append(a.GetIdx())

    used: Set[str] = set()
    hidx_to_name: Dict[int, Tuple[str, str]] = {}

    for hv in sorted(heavy_to_hidxs):
        heavy_atom = molH.GetAtomWithIdx(hv)
        if not heavy_atom.HasProp("ccd_name"):
            raise RuntimeError("Missing ccd_name on heavy atom during H naming")
        heavy_ccd = normalize_ccd_atom_name(heavy_atom.GetProp("ccd_name"))

        normalized_names = (
            normalize_ccd_atom_name(name)
            for name in ccd_heavy_to_hnames.get(heavy_ccd, [])
        )
        pool = [name for name in dict.fromkeys(normalized_names) if name and name not in used]
        base = ccd_like_h_base(heavy_ccd)

        for i, hidx in enumerate(heavy_to_hidxs[hv]):
            if i < len(pool):
                name, source = pool[i], "ccd"
            else:
                name = next_unique_ccd_atom_name(base, used, forbidden_ids)
                source = "synthetic"
            used.add(name)
            hidx_to_name[hidx] = (name, source)

    for h_idx in hydrogens_without_heavy_parent:
        name = next_unique_ccd_atom_name(f"HX{h_idx + 1}", used, forbidden_ids)
        used.add(name)
        hidx_to_name[h_idx] = (name, "synthetic")

    return hidx_to_name


# REFERENCE-ATOM SELECTION FOR GEOMETRY MEASUREMENTS

def atom_priority(atom: Chem.Atom) -> Tuple[int, str]:
    """Sort key: higher atomic number first, then alphabetical CCD name."""
    z = atom.GetAtomicNum()
    name = normalize_ccd_atom_name(atom.GetProp("ccd_name")) if atom.HasProp("ccd_name") else ""
    return (-z, name)


def _heavy_neighbors(atom: Chem.Atom) -> List[Chem.Atom]:
    return sorted(
        (neighbor for neighbor in atom.GetNeighbors() if neighbor.GetAtomicNum() != 1),
        key=atom_priority,
    )


def _named_atom_index(atom: Chem.Atom) -> Tuple[str, int]:
    if not atom.HasProp("ccd_name"):
        raise RuntimeError("Missing ccd_name on geometry reference atom")
    return normalize_ccd_atom_name(atom.GetProp("ccd_name")), atom.GetIdx()


def _measure_finite(
    transform: Callable[..., float], conf: Chem.Conformer, *indices: int
) -> Optional[float]:
    try:
        value = transform(conf, *indices)
    except ValueError:
        return None
    return value if isfinite(value) else None


def _dihedral_deg(conf: Chem.Conformer, h: int, a: int, b: int, c: int) -> Optional[float]:
    # Compare squared sines to reject nearly collinear planes at any bond length.
    h_pos, a_pos, b_pos, c_pos = (conf.GetAtomPosition(idx) for idx in (h, a, b, c))
    axis = b_pos - a_pos
    axis_length_sq = axis.LengthSq()
    for arm in (h_pos - a_pos, c_pos - b_pos):
        if axis.CrossProduct(arm).LengthSq() <= 1e-12 * axis_length_sq * arm.LengthSq():
            return None
    return _measure_finite(rdMolTransforms.GetDihedralDeg, conf, h, a, b, c)


def blank_h_geometry_entry(h_name: str, name_source: str) -> dict:
    return {
        "h_name": h_name,
        "name_source": name_source,
        "bonded_atom": None,
        "bond_length": None,
        "angle_ref_atom": None,
        "dihedral_ref_atom": None,
        "bond_angle_deg": None,
        "dihedral_deg": None,
    }


def build_rdkit_geometry_entries(
    mol: Chem.Mol, hidx_to_name: Dict[int, Tuple[str, str]]
) -> List[dict]:
    """Measure named explicit hydrogens in the selected conformer."""
    conf = mol.GetConformer()
    entries = []
    for h_idx, (h_name, name_source) in hidx_to_name.items():
        entry = blank_h_geometry_entry(h_name, name_source)
        parents = _heavy_neighbors(mol.GetAtomWithIdx(h_idx))
        if not parents:
            entries.append(entry)
            continue

        parent = parents[0]
        a_name, a_idx = _named_atom_index(parent)
        entry["bonded_atom"] = a_name
        length = _measure_finite(rdMolTransforms.GetBondLength, conf, h_idx, a_idx)
        if length is None or length == 0:
            entries.append(entry)
            continue
        entry["bond_length"] = length
        b_candidates = [_named_atom_index(atom) for atom in _heavy_neighbors(parent)]

        def c_candidate_groups(_b_name: str, b_idx: int):
            return (
                [candidate for candidate in b_candidates if candidate[1] != b_idx],
                [
                    _named_atom_index(atom)
                    for atom in _heavy_neighbors(mol.GetAtomWithIdx(b_idx))
                    if atom.GetIdx() != a_idx
                ],
            )

        entry = select_best_h_geometry_entry(
            base_entry=entry,
            b_candidates=b_candidates,
            c_candidate_groups_for_b=c_candidate_groups,
            measure_angle=lambda b: _measure_finite(
                rdMolTransforms.GetAngleDeg, conf, h_idx, a_idx, b
            ),
            measure_dihedral=lambda b, c: _dihedral_deg(conf, h_idx, a_idx, b, c),
        )
        entries.append(entry)
    return entries


def select_best_h_geometry_entry(
    base_entry: dict,
    b_candidates: Sequence[Tuple[str, Any]],
    c_candidate_groups_for_b: Callable[
        [str, Any], Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]
    ],
    measure_angle: Callable[[Any], Optional[float]],
    measure_dihedral: Callable[[Any, Any], Optional[float]],
) -> dict:
    """
    Return the first measurable dihedral for a B with a measured bond angle.

    Try primary C candidates across all eligible B candidates before trying
    fallback C candidates. If no dihedral is measured, retain the first measured
    bond angle or a copy of the base entry if no angle is available.
    """
    best_entry = dict(base_entry)
    prepared_b_candidates = []

    for b_name, b_token in b_candidates:
        angle = measure_angle(b_token)
        if angle is None:
            continue

        candidate = {
            **base_entry,
            "angle_ref_atom": b_name,
            "bond_angle_deg": angle,
        }
        c_groups = c_candidate_groups_for_b(b_name, b_token)
        if not prepared_b_candidates:
            best_entry = candidate
        prepared_b_candidates.append((candidate, b_token, c_groups))

    # Each candidate's C groups are ordered primary, then fallback.
    for group_index in (0, 1):
        for candidate, b_token, c_groups in prepared_b_candidates:
            seen_c_names: Set[str] = set()
            for c_name, c_token in c_groups[group_index]:
                if c_name in seen_c_names:
                    continue
                seen_c_names.add(c_name)

                dihedral = measure_dihedral(b_token, c_token)
                if dihedral is None:
                    continue

                return {
                    **candidate,
                    "dihedral_ref_atom": c_name,
                    "dihedral_deg": dihedral,
                }

    return best_entry
