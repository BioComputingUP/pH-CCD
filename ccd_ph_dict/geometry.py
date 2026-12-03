"""
3D conformer generation and RDKit-based geometry measurement.
"""

from __future__ import annotations

import re
from math import isfinite
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolTransforms
from rdkit.Geometry import Point3D

from .constants import (
    H_CLASH_MMFF_MAX_ITERATIONS,
    H_H_CLASH_DISTANCE,
    H_HEAVY_CLASH_RADIUS_FRACTION,
    METALS,
)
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


def _methylene_names_reversed(
    carbon: Chem.Atom,
    h_indices: list[int],
    names: list[str],
    conf: Chem.Conformer,
    ccd_atom_xyz: Mapping[str, tuple[float, float, float]],
) -> bool:
    """Check whether the two CCD names belong on the opposite generated H atoms."""
    neighbors = _heavy_neighbors(carbon)
    if (
        carbon.GetAtomicNum() != 6
        or len(neighbors) != 2
        or any(bond.GetBondType() != Chem.BondType.SINGLE for bond in carbon.GetBonds())
        or any(name not in ccd_atom_xyz for name in names)
    ):
        return False

    center = conf.GetAtomPosition(carbon.GetIdx())
    first, second = (conf.GetAtomPosition(atom.GetIdx()) - center for atom in neighbors)
    normal = first.CrossProduct(second)
    normal_sq = normal.LengthSq()
    if not isfinite(normal_sq) or normal_sq <= 1e-12:
        return False
    normal.Normalize()

    # Both sets of coordinates share this plane through the CCD heavy atoms.
    generated = [normal.DotProduct(conf.GetAtomPosition(idx) - center) for idx in h_indices]
    reference = [normal.DotProduct(Point3D(*ccd_atom_xyz[name]) - center) for name in names]
    if any(not isfinite(side) or abs(side) <= 1e-3 for side in generated + reference):
        return False
    return (
        generated[0] * generated[1] < 0
        and reference[0] * reference[1] < 0
        and generated[0] * reference[0] < 0
    )


def assign_h_names_ccd_style(
    molH: Chem.Mol,
    ccd_heavy_to_hnames: Dict[str, List[str]],
    forbidden_ids: Set[str],
    *,
    ccd_atom_xyz: Optional[Mapping[str, tuple[float, float, float]]] = None,
) -> Dict[int, Tuple[str, str]]:
    """
    Assign CCD-style names to every hydrogen in molH.
    Names are drawn from ccd_heavy_to_hnames (the pool from the CCD template)
    when possible; otherwise a synthetic name is generated that does not collide
    with any CCD atom ID in forbidden_ids.
    CCD coordinates in the conformer's frame resolve the order of methylene names.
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
    conf = molH.GetConformer() if ccd_atom_xyz and molH.GetNumConformers() else None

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
        h_indices = heavy_to_hidxs[hv]
        if (
            conf is not None
            and ccd_atom_xyz
            and len(h_indices) == len(pool) == 2
            and _methylene_names_reversed(heavy_atom, h_indices, pool, conf, ccd_atom_xyz)
        ):
            pool.reverse()
        base = ccd_like_h_base(heavy_ccd)

        for i, hidx in enumerate(h_indices):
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


def restore_origin_hydrogen_positions(
    mol: Chem.Mol,
    hidx_to_name: Mapping[int, tuple[str, str]],
    ccd_atom_xyz: Optional[Mapping[str, tuple[float, float, float]]],
) -> set[int]:
    """Replace RDKit's origin placeholders with named CCD positions when available."""
    conf = mol.GetConformer()
    unplaced = set()
    ccd_atom_xyz = ccd_atom_xyz or {}
    for idx, (name, source) in hidx_to_name.items():
        if conf.GetAtomPosition(idx).LengthSq() != 0:
            continue
        xyz = ccd_atom_xyz.get(name) if source == "ccd" else None
        if xyz is None or not all(isfinite(value) for value in xyz):
            unplaced.add(idx)
        else:
            conf.SetAtomPosition(idx, Point3D(*xyz))
    return unplaced


def tetrahedral_coordinate_conflicts(mol: Chem.Mol) -> list[str]:
    """Find specified tetrahedral centers whose coordinates disagree with their tags."""
    tags = {Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW}
    centers = [atom for atom in mol.GetAtoms() if atom.GetChiralTag() in tags]
    if not centers:
        return []
    perceived = Chem.Mol(mol)
    Chem.AssignAtomChiralTagsFromStructure(perceived)
    return [
        atom.GetProp("ccd_name") if atom.HasProp("ccd_name") else str(atom.GetIdx())
        for atom in centers
        if atom.GetChiralTag() != perceived.GetAtomWithIdx(atom.GetIdx()).GetChiralTag()
    ]


def repair_hydrogen_clashes(
    mol: Chem.Mol,
    *,
    unplaced_h_indices: Collection[int] = (),
    fixed_h_indices: Collection[int] = (),
) -> tuple[Chem.Mol, Optional[str]]:
    """Return a repaired copy if needed, or the input and any unresolved reason."""
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    hydrogen = atomic_numbers == 1
    if not hydrogen.any():
        return mol, None

    positions = mol.GetConformer().GetPositions()
    usable = np.isfinite(positions).all(axis=1)
    usable[list(unplaced_h_indices)] = False
    # Omit bonded and angle partners (1–2 and 1–3 pairs).
    first, second = np.nonzero(np.triu(
        (Chem.GetDistanceMatrix(mol) >= 3)
        & (hydrogen[:, None] | hydrogen[None, :])
        & (usable[:, None] & usable[None, :]),
        k=1,
    ))
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(int(z)) for z in atomic_numbers])
    cutoff = np.where(
        hydrogen[first] & hydrogen[second],
        H_H_CLASH_DISTANCE,
        H_HEAVY_CLASH_RADIUS_FRACTION * (radii[first] + radii[second]),
    )

    def has_clash(coords: np.ndarray) -> bool:
        distances = np.linalg.norm(coords[first] - coords[second], axis=1)
        return bool(np.any(distances < cutoff))

    if not has_clash(positions):
        return mol, None
    if not usable.all():
        return mol, "the conformer has unplaced atoms"

    trial = Chem.Mol(mol)
    fixed = ~hydrogen
    fixed[list(fixed_h_indices)] = True
    try:
        with rdBase.BlockLogs():
            Chem.GetSymmSSSR(trial)
            properties = rdForceFieldHelpers.MMFFGetMoleculeProperties(trial)
            if properties is None:
                return mol, "MMFF parameters are unavailable"
            force_field = rdForceFieldHelpers.MMFFGetMoleculeForceField(
                trial, properties, ignoreInterfragInteractions=False
            )
            if force_field is None:
                return mol, "MMFF could not build a force field for the conformer"
            for idx in np.flatnonzero(fixed):
                force_field.AddFixedPoint(int(idx))
            force_field.Initialize()
            status = force_field.Minimize(maxIts=H_CLASH_MMFF_MAX_ITERATIONS)
    except (RuntimeError, ValueError) as exc:
        return mol, f"MMFF failed ({type(exc).__name__})"

    if status != 0:
        return mol, "MMFF did not converge"
    optimized = trial.GetConformer().GetPositions()
    if not np.isfinite(optimized).all() or not np.array_equal(positions[fixed], optimized[fixed]):
        return mol, "MMFF produced invalid coordinates or moved fixed atoms"
    if has_clash(optimized):
        return mol, "a short nonbonded contact remains after MMFF"

    # MMFF typing can change aromatic flags on its input. Transfer only coordinates.
    repaired = Chem.Mol(mol)
    repaired.GetConformer().SetPositions(optimized)
    if tetrahedral_coordinate_conflicts(repaired):
        return mol, "the relaxed coordinates disagree with the state's stereochemistry"
    return repaired, None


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
    mol: Chem.Mol,
    hidx_to_name: Dict[int, Tuple[str, str]],
    *,
    unplaced_h_indices: Collection[int] = (),
) -> List[dict]:
    """Measure named explicit hydrogens with known positions in the conformer."""
    conf = mol.GetConformer()
    metal_names = {
        _named_atom_index(atom)[0]
        for atom in mol.GetAtoms()
        if atom.GetSymbol().upper() in METALS and atom.HasProp("ccd_name")
    }
    entries = []
    for h_idx, (h_name, name_source) in hidx_to_name.items():
        if h_idx in unplaced_h_indices:
            continue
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
            metal_reference_names=metal_names,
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
    metal_reference_names: Collection[str] = (),
) -> dict:
    """
    Return the first measurable dihedral for a B with a measured bond angle.

    Try primary C candidates across all eligible B candidates before trying
    fallback C candidates. If no dihedral is measured, retain the first measured
    bond angle or a copy of the base entry if no angle is available. Prefer a
    complete pair of nonmetal references when one is available.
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

    metal_fallback = None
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

                entry = {
                    **candidate,
                    "dihedral_ref_atom": c_name,
                    "dihedral_deg": dihedral,
                }
                if (
                    candidate["angle_ref_atom"] not in metal_reference_names
                    and c_name not in metal_reference_names
                ):
                    return entry
                if metal_fallback is None:
                    metal_fallback = entry

    return metal_fallback if metal_fallback is not None else best_entry
