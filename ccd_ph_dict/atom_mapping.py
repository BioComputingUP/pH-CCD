"""
Atom-mapping utilities.
Translates between canonical SMILES (with atom-map numbers), RDKit atom
indices, and CCD atom names so that protonated states can be matched back to the original CCD template.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
from rdkit import Chem
from rdkit.Chem import rdFMCS
from .models import CCDCompound
from .utils import normalize_ccd_atom_name


def ccd_all_atom_ids(comp: CCDCompound) -> Set[str]:
    """Return the set of all CCD atom IDs in *comp* (used as forbidden names)."""
    return set(comp.atoms.keys())


def assign_ccd_names(
    ms_mol: Chem.Mol,
    ccd_template_noH: Chem.Mol,
    idx_to_ccd_name: Dict[int, str],
) -> Tuple[bool, str]:
    """
    Assign CCD atom names to every heavy atom in *ms_mol*.
    Strategy:
    1. Accept preassigned heavy-atom names when already present.
    2. Recover names from origin-tracking properties (atom-map number or ccd_origin_idx).
    3. Fall back to MCS matching against *ccd_template_noH* when origin
       tracking is incomplete.

    Returns (ok, mode) where mode is one of:
    - "preassigned"
    - "origin_props"
    - "mcs"
    - "mcs_ambiguous"
    - "failed"
    """
    heavy_atoms = [a for a in ms_mol.GetAtoms() if a.GetAtomicNum() != 1]
    if heavy_atoms and all(
        a.HasProp("ccd_name") and a.GetProp("ccd_name").strip() for a in heavy_atoms
    ):
        return True, "preassigned"

    # Clear stale names.
    for a in ms_mol.GetAtoms():
        if a.HasProp("ccd_name"):
            a.ClearProp("ccd_name")

    def _origin_idx(atom: Chem.Atom) -> Optional[int]:
        amap = int(atom.GetAtomMapNum())
        if amap > 0:
            return amap - 1
        if atom.HasProp("ccd_origin_idx"):
            try:
                origin_idx = int(atom.GetProp("ccd_origin_idx"))
                if origin_idx >= 0:
                    return origin_idx
            except Exception:
                pass
        return None

    # --- Origin-property assignment ---
    heavy_count = 0
    mapped_count = 0
    for atom in ms_mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        heavy_count += 1
        origin_idx = _origin_idx(atom)
        if origin_idx is None:
            continue
        name = idx_to_ccd_name.get(origin_idx)
        if not name:
            continue
        atom.SetProp("ccd_name", normalize_ccd_atom_name(name))
        mapped_count += 1

    mapped_names = {
        normalize_ccd_atom_name(atom.GetProp("ccd_name"))
        for atom in ms_mol.GetAtoms()
        if atom.GetAtomicNum() != 1 and atom.HasProp("ccd_name")
    }
    all_heavy_atoms_mapped = heavy_count > 0 and mapped_count == heavy_count
    heavy_names_are_unique = len(mapped_names) == heavy_count
    if all_heavy_atoms_mapped and heavy_names_are_unique:
        return True, "origin_props"

    # --- MCS fallback ---
    m1 = Chem.RemoveHs(Chem.Mol(ccd_template_noH))
    ms_tmp = Chem.Mol(ms_mol)
    for a in ms_tmp.GetAtoms():
        if a.GetAtomicNum() != 1:
            a.SetIntProp("_orig_ms_idx", int(a.GetIdx()))
    m2 = Chem.RemoveHs(ms_tmp)

    def try_mcs(bond_compare, complete_rings) -> Optional[Tuple]:
        res = rdFMCS.FindMCS(
            [m1, m2],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=bond_compare,
            matchValences=False,
            ringMatchesRingOnly=True,
            completeRingsOnly=complete_rings,
            timeout=5,
        )
        if not res.smartsString:
            return None
        patt = Chem.MolFromSmarts(res.smartsString)
        if patt is None:
            return None

        match1_all = m1.GetSubstructMatches(patt, uniquify=False)
        match2_all = m2.GetSubstructMatches(patt, uniquify=False)
        if not match1_all or not match2_all:
            return None

        valid_pairings: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]] = []
        unique_sigs: Set[Tuple[str, ...]] = set()

        for match1 in sorted(match1_all):
            if len(match1) != m2.GetNumAtoms():
                continue
            for match2 in sorted(match2_all):
                if len(match2) != len(match1) or len(match2) != m2.GetNumAtoms():
                    continue
                by_ms_idx: Dict[int, str] = {}
                valid = True
                for i1, i2 in zip(match1, match2):
                    name = idx_to_ccd_name.get(i1)
                    if not name:
                        valid = False
                        break
                    name = normalize_ccd_atom_name(name)
                    a2 = m2.GetAtomWithIdx(i2)
                    if not a2.HasProp("_orig_ms_idx"):
                        valid = False
                        break
                    ms_idx = int(a2.GetIntProp("_orig_ms_idx"))
                    by_ms_idx[ms_idx] = name
                if not valid:
                    continue
                sig = tuple(name for _, name in sorted(by_ms_idx.items()))
                valid_pairings.append((match1, match2, sig))
                unique_sigs.add(sig)

        if not valid_pairings:
            return None

        match1 = min(cand_match1 for cand_match1, _, _ in valid_pairings)

        # Choose the deterministically best match for m2.
        best_match2 = None
        best_sig = None
        for cand_match1, match2, sig in valid_pairings:
            if cand_match1 != match1:
                continue
            if best_sig is None or sig < best_sig:
                best_sig = sig
                best_match2 = match2

        return (match1, best_match2, len(unique_sigs) > 1) if best_match2 else None

    mcs_match = try_mcs(rdFMCS.BondCompare.CompareOrder, True)
    if mcs_match is None:
        mcs_match = try_mcs(rdFMCS.BondCompare.CompareAny, True)
    if mcs_match is None:
        return False, "failed"

    match1, match2, is_ambiguous = mcs_match

    # Apply names from MCS to m2.
    for i1, i2 in zip(match1, match2):
        name = idx_to_ccd_name.get(i1)
        if not name:
            return False, "failed"
        m2.GetAtomWithIdx(i2).SetProp("ccd_name", normalize_ccd_atom_name(name))

    # Transfer names from m2 back to ms_mol.
    for i2 in range(m2.GetNumAtoms()):
        a2 = m2.GetAtomWithIdx(i2)
        if not a2.HasProp("_orig_ms_idx") or not a2.HasProp("ccd_name"):
            return False, "failed"
        ms_idx = int(a2.GetIntProp("_orig_ms_idx"))
        if ms_idx < 0 or ms_idx >= ms_mol.GetNumAtoms():
            return False, "failed"
        a_ms = ms_mol.GetAtomWithIdx(ms_idx)
        if a_ms.GetAtomicNum() == 1:
            return False, "failed"
        a_ms.SetProp("ccd_name", normalize_ccd_atom_name(a2.GetProp("ccd_name")))

    # Final validation.
    for a in ms_mol.GetAtoms():
        if a.GetAtomicNum() != 1 and not a.HasProp("ccd_name"):
            return False, "failed"
    return True, ("mcs_ambiguous" if is_ambiguous else "mcs")
