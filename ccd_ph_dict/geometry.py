"""
3D conformer generation and RDKit-based geometry measurement.
"""

from __future__ import annotations

from contextlib import contextmanager
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdDistGeom, rdMolTransforms

from .models import ConformerPick
from .utils import normalize_ccd_atom_name


# CONFORMER EMBEDDING

@contextmanager
def _suppress_rdkit_logs():
    """
    Temporarily silence RDKit's C++ log channels in this process.
    """
    channels = ("rdApp.debug", "rdApp.info", "rdApp.warning", "rdApp.error")
    try:
        for ch in channels:
            rdBase.DisableLog(ch)
        yield
    finally:
        for ch in channels:
            rdBase.EnableLog(ch)


def embed_single_conformer(mol: Chem.Mol, seed: int) -> Optional[ConformerPick]:
    """
    Generate one deterministic 3D conformer using ETKDGv3.
    Returns a ConformerPick on success, None when embedding fails.
    """
    with _suppress_rdkit_logs():
        try:
            molH = Chem.AddHs(Chem.Mol(mol), addCoords=False)
        except Exception:
            return None

        params = rdDistGeom.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = False

        try:
            cid = rdDistGeom.EmbedMolecule(molH, params)
        except Exception:
            return None

    if cid is None or int(cid) < 0:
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

    if base not in used and base not in forbidden:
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
        neigh = [n for n in a.GetNeighbors() if n.GetAtomicNum() != 1]
        if not neigh or not neigh[0].HasProp("ccd_name"):
            continue
        hv_name = normalize_ccd_atom_name(neigh[0].GetProp("ccd_name"))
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
    for a in molH.GetAtoms():
        if a.GetAtomicNum() != 1:
            continue
        neigh = [n for n in a.GetNeighbors() if n.GetAtomicNum() != 1]
        if neigh:
            heavy_to_hidxs.setdefault(neigh[0].GetIdx(), []).append(a.GetIdx())
    for hv in heavy_to_hidxs:
        heavy_to_hidxs[hv].sort()

    used: Set[str] = set()
    hidx_to_name: Dict[int, Tuple[str, str]] = {}

    for hv in sorted(heavy_to_hidxs.keys()):
        heavy_atom = molH.GetAtomWithIdx(hv)
        if not heavy_atom.HasProp("ccd_name"):
            raise RuntimeError("Missing ccd_name on heavy atom during H naming")
        heavy_ccd = normalize_ccd_atom_name(heavy_atom.GetProp("ccd_name"))

        pool = [
            normalize_ccd_atom_name(x)
            for x in ccd_heavy_to_hnames.get(heavy_ccd, [])
            if x and normalize_ccd_atom_name(x) not in used
        ]
        base = ccd_like_h_base(heavy_ccd)

        for i, hidx in enumerate(heavy_to_hidxs[hv]):
            if i < len(pool):
                name, source = pool[i], "ccd"
            else:
                name = next_unique_ccd_atom_name(base, used, forbidden_ids)
                source = "synthetic"
            used.add(name)
            hidx_to_name[hidx] = (name, source)

    return hidx_to_name


# REFERENCE-ATOM SELECTION FOR GEOMETRY MEASUREMENTS

def atom_priority(atom: Chem.Atom) -> Tuple[int, str]:
    """Sort key: higher atomic number first, then alphabetical CCD name."""
    z = atom.GetAtomicNum()
    name = normalize_ccd_atom_name(atom.GetProp("ccd_name")) if atom.HasProp("ccd_name") else ""
    return (-z, name)


# GEOMETRY MEASUREMENT HELPERS

def angle_deg(conf: Chem.Conformer, i: int, j: int, k: int) -> float:
    """Return the bond angle i–j–k in degrees."""
    return float(rdMolTransforms.GetAngleDeg(conf, i, j, k))


def bond_length_angstrom(conf: Chem.Conformer, i: int, j: int) -> float:
    """Return the i–j bond length in Ångström."""
    return float(rdMolTransforms.GetBondLength(conf, i, j))


def dihedral_deg(conf: Chem.Conformer, i: int, j: int, k: int, l: int) -> float:
    """Return the i–j–k–l dihedral angle in degrees."""
    return float(rdMolTransforms.GetDihedralDeg(conf, i, j, k, l))


def geometry_entry_score(entry: dict) -> Tuple[int, int, int, int, int]:
    """Rank partial H-geometry entries by completeness."""
    return (
        1 if entry.get("dihedral_defined", False) else 0,
        1 if entry.get("dihedral_deg") is not None else 0,
        1 if entry.get("bond_angle_deg") is not None else 0,
        1 if entry.get("bond_length") is not None else 0,
        1 if entry.get("angle_ref_atom") is not None else 0,
    )


_COMPLETE_GEOMETRY_SCORE = (1, 1, 1, 1, 1)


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
    Select the best H geometry entry from prioritized B/C candidates.

    The traversal order matches the PyMOL path:
    1. Traverse B candidates in deterministic order.
    2. Try primary C candidates for every B first.
    3. Use the first valid primary C for each B.
    4. Only if no primary C yields a complete geometry, retry with fallback C
       candidates for every B.
    5. Return the first complete geometry; otherwise keep the highest-scoring
       partial geometry, preserving traversal priority for ties.
    """
    best_entry = dict(base_entry)
    best_score = geometry_entry_score(best_entry)
    prepared_b_candidates = []

    for b_name, b_token in b_candidates:
        candidate = dict(base_entry)
        candidate["angle_ref_atom"] = b_name
        candidate["bond_angle_deg"] = measure_angle(b_token)
        primary_c_candidates, fallback_c_candidates = c_candidate_groups_for_b(
            b_name, b_token
        )
        prepared_b_candidates.append(
            (
                candidate,
                b_name,
                b_token,
                primary_c_candidates,
                fallback_c_candidates,
            )
        )

        candidate_score = geometry_entry_score(candidate)
        if candidate_score > best_score:
            best_entry = candidate
            best_score = candidate_score

    def consider_dihedral_candidate(candidate: dict, c_name: str, dih: float) -> bool:
        nonlocal best_entry, best_score
        dihedral_candidate = dict(candidate)
        dihedral_candidate["dihedral_ref_atom"] = c_name
        dihedral_candidate["dihedral_deg"] = dih
        dihedral_candidate["dihedral_defined"] = True
        candidate_score = geometry_entry_score(dihedral_candidate)

        if candidate_score == _COMPLETE_GEOMETRY_SCORE:
            best_entry = dihedral_candidate
            best_score = candidate_score
            return True
        if candidate_score > best_score:
            best_entry = dihedral_candidate
            best_score = candidate_score
        return False

    def try_c_phase(c_group_index: int) -> bool:
        for (
            candidate,
            _b_name,
            b_token,
            primary_c_candidates,
            fallback_c_candidates,
        ) in prepared_b_candidates:
            c_candidates = (
                primary_c_candidates if c_group_index == 0 else fallback_c_candidates
            )
            seen_c_names: Set[str] = set()
            for c_name, c_token in c_candidates:
                if c_name in seen_c_names:
                    continue
                seen_c_names.add(c_name)

                dih = measure_dihedral(b_token, c_token)
                if dih is None:
                    continue
                if consider_dihedral_candidate(candidate, c_name, dih):
                    return True
                break
        return False

    primary_found_complete = try_c_phase(c_group_index=0)
    if not primary_found_complete:
        try_c_phase(c_group_index=1)

    return best_entry
