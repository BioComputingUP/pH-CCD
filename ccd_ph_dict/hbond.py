"""
Hydrogen-bond donor/acceptor detection and formal-charge extraction.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Callable, List, Optional, Set, Tuple

from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures, rdMolChemicalFeatures
from rdkit.Chem.rdchem import BondType

from .constants import DeviationCode
from .models import CCDCompound
from .utils import normalize_ccd_atom_name, normalize_element_symbol

try:
    from openbabel import openbabel as ob
except Exception:
    ob = None


# RDKIT-BASED DETECTION

@lru_cache(maxsize=1)
def _get_feature_factory() -> ChemicalFeatures.MolChemicalFeatureFactory:
    """Load and cache the RDKit BaseFeatures.fdef chemical-feature factory."""
    fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    if not os.path.exists(fdef):
        raise RuntimeError(f"RDKit feature definition file not found: {fdef}")
    return rdMolChemicalFeatures.BuildFeatureFactory(fdef)


def compute_hbond_rdkit(mol: Chem.Mol) -> Tuple[List[str], List[str]]:
    """
    Compute H-bond donors/acceptors using the RDKit feature factory with
    manual corrections for negatively charged oxygens and carbonyl groups.
    mol should already have H atoms removed.
    Returns (sorted_donors, sorted_acceptors) as CCD atom names.
    """
    donors: Set[str] = set()
    acceptors: Set[str] = set()
    factory = _get_feature_factory()

    try:
        mH = Chem.AddHs(Chem.Mol(mol), addCoords=False)
    except Exception:
        mH = Chem.Mol(mol)

    for feat in factory.GetFeaturesForMol(mH):
        fam = feat.GetFamily()
        if fam not in ("Donor", "Acceptor"):
            continue
        for idx in feat.GetAtomIds():
            atom = mH.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() == 1 or not atom.HasProp("ccd_name"):
                continue
            name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))
            (donors if fam == "Donor" else acceptors).add(name)

    # Manual corrections
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 8 or not atom.HasProp("ccd_name"):  # Only for O
            continue
        name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))

        # Negatively charged oxygens are always acceptors.
        if int(atom.GetFormalCharge()) < 0:
            acceptors.add(name)

        # Carbonyl oxygens (C=O) are generally acceptors.
        for bond in atom.GetBonds():
            other = bond.GetOtherAtom(atom)
            if (
                other.GetAtomicNum() == 6
                and bond.GetBondType() == BondType.DOUBLE
            ):
                acceptors.add(name)
                break

    return sorted(donors), sorted(acceptors)


# OPENBABEL-BASED DETECTION

_SPECIAL_ACCEPTOR_HALOGEN_ATOMIC_NUMS = {9, 17, 35, 53}
_SPECIAL_ACCEPTOR_HALOGEN_SYMBOLS = {"F", "Cl", "Br", "I"}


def _should_force_special_acceptor_atomic_num(
    atomic_num: int,
    charge: int,
    has_any_bond: bool,
) -> bool:
    """Return True when the atom should be force-added as an acceptor."""
    if atomic_num == 16:
        return charge <= 0 and has_any_bond
    if atomic_num in _SPECIAL_ACCEPTOR_HALOGEN_ATOMIC_NUMS:
        return has_any_bond or charge < 0
    return False


def _should_force_special_acceptor_symbol(
    element_symbol: str,
    charge: int,
    has_any_bond: bool,
) -> bool:
    """Symbol-based equivalent of the special-acceptor rule."""
    if element_symbol == "S":
        return charge <= 0 and has_any_bond
    if element_symbol in _SPECIAL_ACCEPTOR_HALOGEN_SYMBOLS:
        return has_any_bond or charge < 0
    return False


def augment_special_acceptors_from_mol(
    mol: Chem.Mol,
    acceptors: Set[str],
) -> None:
    """
    Add acceptor assignments for non-O/N atoms not covered by baseline models.
    Rules:
    - Sulfur (S): acceptor when formal charge is not positive and the atom has
      at least one bond.
    - Halogens (F, Cl, Br, I): acceptor when the atom has at least one bond,
      or when formal charge is negative.
    """
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 or not atom.HasProp("ccd_name"):
            continue
        atomic_num = int(atom.GetAtomicNum())
        charge = int(atom.GetFormalCharge())
        degree = int(atom.GetDegree())
        total_h = int(atom.GetTotalNumHs(includeNeighbors=True))
        has_any_bond = (degree + total_h) > 0
        name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))

        if _should_force_special_acceptor_atomic_num(
            atomic_num, charge, has_any_bond
        ):
            acceptors.add(name)


def augment_special_acceptors_from_comp(
    comp: CCDCompound,
    acceptors: Set[str],
) -> None:
    """
    Apply the same sulfur/halogen acceptor augmentation using raw CCD records.
    This is used by direct CCD/PyMOL paths that do not have a trustworthy
    sanitised RDKit molecule available.
    """
    bond_counts: dict[str, int] = {}
    for bond in comp.bonds:
        a1 = normalize_ccd_atom_name(bond.atom_id_1)
        a2 = normalize_ccd_atom_name(bond.atom_id_2)
        bond_counts[a1] = bond_counts.get(a1, 0) + 1  # Increase the bond count of each
        bond_counts[a2] = bond_counts.get(a2, 0) + 1

    for atom_id, atom in comp.atoms.items():
        elem = normalize_element_symbol(atom.element)
        if elem == "H" or not elem:
            continue
        has_any_bond = bond_counts.get(normalize_ccd_atom_name(atom_id), 0) > 0
        charge = int(atom.charge)
        if _should_force_special_acceptor_symbol(elem, charge, has_any_bond):
            acceptors.add(normalize_ccd_atom_name(atom_id))


def compute_hbond_openbabel(
    mol: Chem.Mol,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Set[str], Set[str], bool]:
    """
    Extract H-bond donor/acceptor information via the OpenBabel Python API.
    Uses MOL-format round-tripping with atom-map numbers to maintain a
    reliable heavy-atom correspondence between RDKit and OpenBabel.
    Returns (donors, acceptors, success).  success is False when
    OpenBabel is unavailable or the atom mapping is incomplete.
    """
    donors: Set[str] = set()
    acceptors: Set[str] = set()

    if ob is None:  # OpenBabel
        return donors, acceptors, False

    try:
        # Stamp atom map numbers onto heavy atoms for later recovery.
        m_tagged = Chem.Mol(mol)
        for a in m_tagged.GetAtoms():
            if a.GetAtomicNum() != 1:
                a.SetAtomMapNum(int(a.GetIdx()) + 1)

        mol_h = Chem.AddHs(m_tagged)
        mol_block = Chem.MolToMolBlock(mol_h)
        if not mol_block:
            return donors, acceptors, False

        conv = ob.OBConversion()
        if not conv.SetInFormat("mol"):
            return donors, acceptors, False

        obmol = ob.OBMol()  # the OB equivalent of an RDKit molecule
        if not conv.ReadString(obmol, mol_block):
            return donors, acceptors, False

        def get_mapnum(oba) -> int:
            for attr in ("GetMapIdx", "GetAtomMap"):
                fn = getattr(oba, attr, None)
                if fn:
                    try:
                        return int(fn())
                    except Exception:
                        pass
            return 0

        # Build OpenBabel-index → RDKit-index correspondence.
        ob_to_rdkit = {}
        used_rdkit: Set[int] = set()
        rdkit_heavy_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        rdkit_idx_by_map = {
            int(a.GetIdx()) + 1: int(a.GetIdx()) for a in rdkit_heavy_atoms
        }
        rdkit_heavy_count = len(rdkit_heavy_atoms)
        ob_heavy_atoms = []

        for oba in ob.OBMolAtomIter(obmol):
            if oba.GetAtomicNum() == 1:
                continue
            ob_heavy_atoms.append(oba)
            ob_idx = int(oba.GetIdx())
            map_num = get_mapnum(oba)
            if map_num <= 0:
                continue
            rdkit_idx = rdkit_idx_by_map.get(map_num)
            if rdkit_idx is not None and rdkit_idx not in used_rdkit:
                ob_to_rdkit[ob_idx] = rdkit_idx
                used_rdkit.add(rdkit_idx)

        if len(ob_to_rdkit) != rdkit_heavy_count:
            # Fallback attempt using atom order
            if (
                len(ob_heavy_atoms) == rdkit_heavy_count
                and all(
                    int(oba.GetAtomicNum()) == int(rda.GetAtomicNum())
                    for oba, rda in zip(ob_heavy_atoms, rdkit_heavy_atoms)
                )
            ):
                ob_to_rdkit = {
                    int(oba.GetIdx()): int(rda.GetIdx())
                    for oba, rda in zip(ob_heavy_atoms, rdkit_heavy_atoms)
                }
            else:
                if logger:
                    logger.debug(
                        "OpenBabel atom mapping incomplete (%d/%d)",
                        len(ob_to_rdkit), rdkit_heavy_count,
                    )
                return donors, acceptors, False

        if len(ob_to_rdkit) != rdkit_heavy_count:
            if logger:
                logger.debug(
                    "OpenBabel atom mapping incomplete (%d/%d)",
                    len(ob_to_rdkit), rdkit_heavy_count,
                )
            return donors, acceptors, False

        # Collect H-bond properties for each mapped atom
        for oba in ob.OBMolAtomIter(obmol):
            if oba.GetAtomicNum() == 1:
                continue
            rdkit_idx = ob_to_rdkit.get(int(oba.GetIdx()))
            if rdkit_idx is None:
                continue
            rdkit_atom = mol.GetAtomWithIdx(rdkit_idx)
            if not rdkit_atom.HasProp("ccd_name"):
                continue
            ccd_name = normalize_ccd_atom_name(rdkit_atom.GetProp("ccd_name"))

            if hasattr(oba, "IsHbondDonor") and bool(oba.IsHbondDonor()):
                donors.add(ccd_name)

            if hasattr(oba, "IsHbondAcceptor") and bool(oba.IsHbondAcceptor()):
                acceptors.add(ccd_name)
            elif hasattr(oba, "IsHbondAcceptorSimple") and bool(oba.IsHbondAcceptorSimple()):
                acceptors.add(ccd_name)

        return donors, acceptors, True

    except Exception as e:
        if logger:
            logger.debug("OpenBabel H-bond extraction failed: %s", type(e).__name__)
        return donors, acceptors, False


# SINGLE-HEAVY-ATOM RULE FALLBACK

def _single_heavy_hetero_hbond_fallback(
    mol: Chem.Mol,
) -> Optional[Tuple[List[str], List[str]]]:
    """
    Rule-based H-bond assignment for molecules with exactly one heavy atom
    (N or O).  Used as a safety net after OpenBabel/RDKit for bare ions.
    """
    heavy_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(heavy_atoms) != 1:
        return None
    atom = heavy_atoms[0]
    if atom.GetAtomicNum() not in (7, 8):
        return None
    if not atom.HasProp("ccd_name"):
        return None

    atom_name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))
    h_count = int(atom.GetTotalNumHs(includeNeighbors=True))
    charge = int(atom.GetFormalCharge())

    donors: Set[str] = set()
    acceptors: Set[str] = set()
    if h_count > 0:
        donors.add(atom_name)
    if charge <= 0:
        acceptors.add(atom_name)

    return sorted(donors), sorted(acceptors)


# COMBINED PUBLIC API

def compute_hbond_donors_acceptors_ccd(
    mol: Chem.Mol,
    logger: Optional[logging.Logger] = None,
    deviation_warn: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Compute H-bond donors/acceptors with CCD heavy-atom names.
    Tries OpenBabel first, then falls back to RDKit.
    The single-heavy-atom rule fallback is applied on top of either result
    when the primary method returns empty sets for a bare heteroatom ion.
    """
    m = Chem.RemoveHs(Chem.Mol(mol))
    single_heavy_fallback = _single_heavy_hetero_hbond_fallback(m)

    def warn_rdkit_fallback() -> None:
        if logger:
            logger.debug("OpenBabel unavailable or failed; using RDKit H-bond detection")
        if deviation_warn is not None:
            deviation_warn(
                DeviationCode.OPENBABEL_HBOND_RDKIT_FALLBACK,
                "OpenBabel H-bond extraction failed; RDKit assigned H-bond donor/acceptor behavior",
            )

    if ob is not None:
        donors, acceptors, ok = compute_hbond_openbabel(m, logger)
        if ok:
            if single_heavy_fallback is not None:
                fb_donors, fb_acceptors = single_heavy_fallback
                if not donors and fb_donors:
                    donors = set(fb_donors)
                if not acceptors and fb_acceptors:
                    acceptors = set(fb_acceptors)
            augment_special_acceptors_from_mol(m, acceptors)
            return sorted(donors), sorted(acceptors)
        warn_rdkit_fallback()
    else:
        warn_rdkit_fallback()

    donors_rdkit, acceptors_rdkit = compute_hbond_rdkit(m)
    if single_heavy_fallback is not None:
        fb_donors, fb_acceptors = single_heavy_fallback
        if not donors_rdkit and fb_donors:
            donors_rdkit = fb_donors
        if not acceptors_rdkit and fb_acceptors:
            acceptors_rdkit = fb_acceptors

    acceptors = set(acceptors_rdkit)
    augment_special_acceptors_from_mol(m, acceptors)
    return donors_rdkit, sorted(acceptors)


def compute_formal_charge_atoms_ccd(mol: Chem.Mol) -> Tuple[List[str], List[str]]:
    """
    Return the names of cationic (charge > 0) and anionic (charge < 0)
    heavy atoms in mol, in sorted CCD-name order.
    """
    cationic: Set[str] = set()
    anionic: Set[str] = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1 or not atom.HasProp("ccd_name"):
            continue
        name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))
        charge = int(atom.GetFormalCharge())
        if charge > 0:
            cationic.add(name)
        elif charge < 0:
            anionic.add(name)
    return sorted(cationic), sorted(anionic)


def compute_charge_summary_from_ccd(
    comp: CCDCompound,
) -> Tuple[int, List[str], List[str]]:
    """
    Read total formal charge and per-atom charged-site names directly from
    CCD atom-charge fields (without building a molecule).
    Returns (total_formal_charge, sorted_cationic_names, sorted_anionic_names).
    """
    from .utils import is_hydrogen_symbol  # local import to avoid circularity

    formal_charge = 0
    cationic: Set[str] = set()
    anionic: Set[str] = set()

    for atom_id, atom in comp.atoms.items():
        ch = int(atom.charge)
        formal_charge += ch
        if is_hydrogen_symbol(atom.element):
            continue
        name = normalize_ccd_atom_name(atom_id)
        if ch > 0:
            cationic.add(name)
        elif ch < 0:
            anionic.add(name)

    return int(formal_charge), sorted(cationic), sorted(anionic)
