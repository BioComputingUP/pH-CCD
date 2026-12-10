"""Match predicted heavy-atom graphs to their CCD atom identities."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from math import isfinite

from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdMolTransforms

from .models import CCDCompound


_MAX_MAPPING_MATCHES = 4096
_TETRAHEDRAL_TAGS = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
_NON_TETRAHEDRAL_TAGS = {
    Chem.ChiralType.CHI_SQUAREPLANAR,
    Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL,
    Chem.ChiralType.CHI_OCTAHEDRAL,
}
_DOUBLE_BOND_TRANS = {
    Chem.BondStereo.STEREOE: True,
    Chem.BondStereo.STEREOTRANS: True,
    Chem.BondStereo.STEREOZ: False,
    Chem.BondStereo.STEREOCIS: False,
}


class CCDStereoMappingError(ValueError):
    """A predicted state has no stereo-compatible mapping to the CCD frame."""


def ccd_all_atom_ids(comp: CCDCompound) -> set[str]:
    """Return all CCD atom IDs for use as reserved hydrogen names."""
    return set(comp.atoms)


def _dihedral_stereo_conflicts(
    conformer: Chem.Conformer, references: tuple[int, int, int, int], trans: bool
) -> bool:
    try:
        angle = abs(rdMolTransforms.GetDihedralDeg(conformer, *references))
    except ValueError:
        return True
    return not isfinite(angle) or abs(angle - 90.0) <= 1e-3 or (angle > 90.0) != trans


def apply_ccd_double_bond_stereo(
    template: Chem.Mol, comp: CCDCompound, *, check_coordinates: bool = True
) -> dict[tuple[str, str], str]:
    """Fill unassigned E/Z tags, checking the coordinate frame by default."""
    declarations = {
        frozenset((bond.atom_id_1, bond.atom_id_2)): bond.stereo_config
        for bond in comp.bonds if bond.stereo_config in {"E", "Z"}
    }
    if not declarations:
        return {}

    candidates = {}
    skipped = {}
    for stereo in Chem.FindPotentialStereo(template):
        if stereo.type != Chem.StereoType.Bond_Double:
            continue
        bond = template.GetBondWithIdx(stereo.centeredOn)
        if bond.GetStereo() in _DOUBLE_BOND_TRANS:
            continue
        names = (bond.GetBeginAtom().GetProp("ccd_name"), bond.GetEndAtom().GetProp("ccd_name"))
        declared = declarations.get(frozenset(names))
        if declared is None:
            continue
        left, _, right, _ = stereo.controllingAtoms
        # A double bond can have potential stereo without two atom references,
        # for example when one end of a C=N bond has no heavy substituent.
        if max(left, right) >= template.GetNumAtoms():
            skipped[names] = "missing RDKit stereo reference"
            continue
        bond.SetStereoAtoms(left, right)
        bond.SetStereo(Chem.BondStereo.STEREOCIS)
        candidates[bond.GetIdx()] = (declared, names)
    if not candidates:
        return skipped

    # Cis relative to the chosen references can be E or Z in CIP order.
    rdCIPLabeler.AssignCIPLabels(template, atomsToLabel=[], bondsToLabel=list(candidates))
    conformer = template.GetConformer() if check_coordinates else None
    for index, (declared, names) in candidates.items():
        bond = template.GetBondWithIdx(index)
        if not bond.HasProp("_CIPCode"):
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            skipped[names] = "could not assign an E/Z label"
            continue
        trans = bond.GetProp("_CIPCode").upper() != declared
        bond.ClearProp("_CIPCode")
        left, right = bond.GetStereoAtoms()
        references = (left, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), right)
        if conformer is not None and _dihedral_stereo_conflicts(conformer, references, trans):
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            skipped[names] = "coordinates do not support declared E/Z"
        elif trans:
            bond.SetStereo(Chem.BondStereo.STEREOTRANS)
    return skipped


def _double_bond_stereo_conflicts(
    source: Chem.Bond,
    target: Chem.Bond,
    match: tuple[int, ...],
    conformer: Chem.Conformer | None,
) -> bool:
    target_trans = _DOUBLE_BOND_TRANS.get(target.GetStereo())
    if target_trans is None:
        return False

    begin, end = source.GetBeginAtomIdx(), source.GetEndAtomIdx()
    refs = tuple(target.GetStereoAtoms())
    if len(refs) != 2:
        return True
    left, right = refs if target.GetBeginAtomIdx() == match[begin] else refs[::-1]

    if conformer is not None:
        # Use the predicted reference atoms in the actual CCD frame. Their
        # priority can change on protonation, and a double bond can move.
        try:
            references = (match.index(left), begin, end, match.index(right))
        except ValueError:
            return True
        return _dihedral_stereo_conflicts(conformer, references, target_trans)

    source_trans = _DOUBLE_BOND_TRANS.get(source.GetStereo())
    if source_trans is None:
        return False
    source_left, source_right = source.GetStereoAtoms()
    switched_reference = (match[source_left] != left) != (match[source_right] != right)
    return (source_trans != target_trans) != switched_reference


def _mapping_score(
    template: Chem.Mol,
    predicted: Chem.Mol,
    match: tuple[int, ...],
    conformer: Chem.Conformer | None,
) -> tuple[int, int, int]:
    """Prefer compatible stereochemistry and fewer changes to CCD chemistry."""
    stereo_changes = atom_changes = bond_changes = 0
    for source, idx in zip(template.GetAtoms(), match):
        target = predicted.GetAtomWithIdx(idx)
        atom_changes += source.GetFormalCharge() != target.GetFormalCharge()
        atom_changes += source.GetTotalNumHs() != target.GetTotalNumHs(includeNeighbors=True)
        atom_changes += source.GetIsAromatic() != target.GetIsAromatic()
        if source.GetChiralTag() in _TETRAHEDRAL_TAGS and target.GetChiralTag() in _TETRAHEDRAL_TAGS:
            neighbor_order = {atom.GetIdx(): i for i, atom in enumerate(target.GetNeighbors())}
            mapped_order = [neighbor_order[match[atom.GetIdx()]] for atom in source.GetNeighbors()]
            odd = sum(i > j for i, j in combinations(mapped_order, 2)) % 2
            stereo_changes += (source.GetChiralTag() != target.GetChiralTag()) != bool(odd)

    for bond in template.GetBonds():
        target = predicted.GetBondBetweenAtoms(match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()])
        stereo_changes += _double_bond_stereo_conflicts(bond, target, match, conformer)
        bond_changes += bond.GetBondType() != target.GetBondType()
        bond_changes += bond.GetIsAromatic() != target.GetIsAromatic()
    return stereo_changes, bond_changes + atom_changes, bond_changes


def _assigned_chemistry(
    template: Chem.Mol, predicted: Chem.Mol, match: tuple[int, ...]
) -> tuple[tuple, tuple]:
    """Describe the predicted atoms and bonds in CCD order."""
    atoms = tuple(
        (
            atom.GetFormalCharge(),
            atom.GetTotalNumHs(includeNeighbors=True),
            atom.GetIsAromatic(),
            atom.GetNumRadicalElectrons(),
        )
        for atom in (predicted.GetAtomWithIdx(idx) for idx in match)
    )
    bonds = tuple(
        (bond.GetBondType(), bond.GetIsAromatic(), bond.GetIsConjugated(), bond.GetStereo())
        for bond in (
            predicted.GetBondBetweenAtoms(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()])
            for b in template.GetBonds()
        )
    )
    return atoms, bonds


def _named_mapping(template: Chem.Mol, predicted: Chem.Mol, atom_order: tuple[int, ...]) -> Chem.Mol:
    mapped = Chem.RenumberAtoms(predicted, atom_order)
    # pKasso's export has a 2D depiction. Geometry comes from the CCD template.
    mapped.RemoveAllConformers()
    for source, target in zip(template.GetAtoms(), mapped.GetAtoms()):
        if source.HasProp("ccd_name"):
            target.SetProp("ccd_name", source.GetProp("ccd_name"))
        monomer_info = source.GetMonomerInfo()
        if monomer_info is not None:
            target.SetMonomerInfo(monomer_info)
    return mapped


def _coordination_arrangement(atom: Chem.Atom) -> tuple[Chem.ChiralType, int] | None:
    tag = atom.GetChiralTag()
    if tag in _NON_TETRAHEDRAL_TAGS and atom.HasProp("_chiralPermutation"):
        permutation = atom.GetIntProp("_chiralPermutation")
        if permutation:
            return tag, permutation
    return None


def _coordination_score(
    mapped: Chem.Mol, with_coordinates: Callable[[Chem.Mol], Chem.Mol | None],
) -> tuple[int, int]:
    specified = [
        (atom.GetIdx(), arrangement)
        for atom in mapped.GetAtoms()
        if (arrangement := _coordination_arrangement(atom)) is not None
    ]
    seeded = with_coordinates(mapped)
    if seeded is None:
        return 0, len(specified)
    Chem.RemoveStereochemistry(seeded)
    Chem.AssignStereochemistryFrom3D(seeded)
    conflicts = unverified = 0
    # Stereo permutations are comparable here because both molecules have
    # the same atom and neighbor order.
    for idx, expected in specified:
        observed = _coordination_arrangement(seeded.GetAtomWithIdx(idx))
        if observed is None:
            unverified += 1
        elif observed != expected:
            conflicts += 1
    return conflicts, unverified


def map_to_ccd_template(
    predicted: Chem.Mol,
    template: Chem.Mol,
    *,
    with_coordinates: Callable[[Chem.Mol], Chem.Mol | None] | None = None,
) -> tuple[Chem.Mol, bool, bool]:
    """Map heavy atoms to CCD order, keeping any supported explicit H atoms.

    The coordinate builder uses CCD names to place candidates, including their retained hydrogens.
    """
    retained_h = [atom for atom in predicted.GetAtoms() if atom.GetAtomicNum() == 1]
    for atom in retained_h:
        if atom.GetIsotope() or atom.GetFormalCharge() or atom.GetDegree() != 1:
            raise ValueError("Unsupported explicit hydrogen in pKasso state")
        parent = atom.GetNeighbors()[0]
        if (
            parent.GetAtomicNum() not in (15, 16)
            or parent.GetChiralTag() not in _NON_TETRAHEDRAL_TAGS
        ):
            raise ValueError("Unsupported explicit hydrogen in pKasso state")

    # Each retained H has exactly one bond to a heavy atom, so the counts
    # and query below compare heavy-atom graphs while keeping the stereo ligand.
    if (
        template.GetNumAtoms() != predicted.GetNumAtoms() - len(retained_h)
        or template.GetNumBonds() != predicted.GetNumBonds() - len(retained_h)
        or not template.GetNumAtoms()
    ):
        raise ValueError("pKasso changed the heavy-atom or bond count")

    # Exact element/isotope queries and generic bonds allow proton transfers,
    # resonance and tautomerization while requiring a full graph isomorphism.
    query = Chem.RWMol(template)
    for atom in template.GetAtoms():
        query.ReplaceAtom(
            atom.GetIdx(),
            Chem.AtomFromSmarts(f"[{atom.GetIsotope()}#{atom.GetAtomicNum()}]"),
        )
    params = Chem.AdjustQueryParameters()
    params.makeBondsGeneric = True
    params.adjustDegree = False
    query = Chem.AdjustQueryProperties(query, params)
    max_matches = _MAX_MAPPING_MATCHES
    matches: tuple[tuple[int, ...], ...] = predicted.GetSubstructMatches(
        query, uniquify=False, maxMatches=max_matches
    )
    if not matches:
        raise ValueError("pKasso changed heavy-atom identity or connectivity")

    search_limit_reached = False
    if len(matches) == max_matches:
        max_matches *= 2
        # One extra match tells us whether the larger search really was cut short.
        matches = predicted.GetSubstructMatches(query, uniquify=False, maxMatches=max_matches + 1)
        search_limit_reached = len(matches) > max_matches
        matches = matches[:max_matches]

    conformer = template.GetConformer() if template.GetNumConformers() else None
    if conformer is not None and not conformer.Is3D():
        conformer = None
    if search_limit_reached and not any(
        _mapping_score(template, predicted, match, conformer)[0] == 0 for match in matches
    ):
        # Symmetric branches can fill the cap before a stereo-compatible match.
        for atom in template.GetAtoms():
            if atom.GetChiralTag() in _TETRAHEDRAL_TAGS:
                query.GetAtomWithIdx(atom.GetIdx()).SetChiralTag(atom.GetChiralTag())
        for bond in template.GetBonds():
            if bond.GetStereo() in _DOUBLE_BOND_TRANS:
                query_bond = query.GetBondWithIdx(bond.GetIdx())
                # RDKit uses the bond type for stereo matching. The query
                # predicate remains generic so bond order can still change.
                query_bond.SetBondType(Chem.BondType.DOUBLE)
                query_bond.SetStereoAtoms(*bond.GetStereoAtoms())
                query_bond.SetStereo(bond.GetStereo())
        stereo_params = Chem.SubstructMatchParameters()
        stereo_params.uniquify = False
        stereo_params.maxMatches = max_matches
        stereo_params.useChirality = True
        stereo_params.specifiedStereoQueryMatchesUnspecified = True
        matches = predicted.GetSubstructMatches(query, stereo_params)
        if not matches:
            raise CCDStereoMappingError("pKasso stereochemistry conflicts with CCD atom mapping")

    # Rank equally good assignments by predicted chemistry in CCD atom order.
    # This keeps asymmetric features on the same CCD atoms if RDKit reorders
    # the prediction. Use indices only when the predicted atoms are equivalent.
    ranks = Chem.CanonicalRankAtoms(predicted, breakTies=False)
    best_score = None
    best_match: tuple[int, ...] = matches[0]
    best_chemistry = None
    ambiguous = False
    retained_indices = tuple(atom.GetIdx() for atom in retained_h)
    coordination_coordinates = (
        with_coordinates
        if with_coordinates is not None and conformer is not None and any(
            _coordination_arrangement(atom) is not None for atom in predicted.GetAtoms()
        )
        else None
    )
    for match in matches:
        conflicts, chemistry_changes, bond_changes = _mapping_score(template, predicted, match, conformer)
        unverified = 0
        if coordination_coordinates is not None and not conflicts:
            candidate = _named_mapping(template, predicted, match + retained_indices)
            conflicts, unverified = _coordination_score(candidate, coordination_coordinates)
        score = conflicts, unverified, chemistry_changes, bond_changes
        if best_score is None or score < best_score:
            best_score = score
            best_match = match
            best_chemistry = None
            ambiguous = False
        elif score == best_score:
            if not ambiguous:
                if best_chemistry is None:
                    best_chemistry = _assigned_chemistry(template, predicted, best_match)
                ambiguous = _assigned_chemistry(template, predicted, match) != best_chemistry
            match_key = tuple(ranks[idx] for idx in match), match
            best_key = tuple(ranks[idx] for idx in best_match), best_match
            if match_key < best_key:
                best_match = match
    if best_score is None:
        raise ValueError("pKasso changed heavy-atom identity or connectivity")
    if best_score[0]:
        raise CCDStereoMappingError("pKasso stereochemistry conflicts with CCD atom mapping")

    for atom in retained_h:
        parent = atom.GetNeighbors()[0]
        source = template.GetAtomWithIdx(best_match.index(parent.GetIdx()))
        if (
            source.GetFormalCharge() != parent.GetFormalCharge()
            or source.GetTotalNumHs() != parent.GetTotalNumHs(includeNeighbors=True)
            or any(
                bond.GetBondType()
                != predicted.GetBondBetweenAtoms(
                    parent.GetIdx(), best_match[bond.GetOtherAtomIdx(source.GetIdx())]
                ).GetBondType()
                for bond in source.GetBonds()
            )
        ):
            raise ValueError("Retained hydrogen site differs from the CCD template")

    mapped = _named_mapping(template, predicted, best_match + retained_indices)
    return mapped, ambiguous, search_limit_reached
