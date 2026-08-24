"""
Protonation-state builders.
Three strategies:
    - AminoAcidProtonationBuilder: Deterministic pKa-model for the 20 standard amino acids.
    - NucleotideProtonationBuilder: Deterministic pKa-model for RNA/DNA nucleotide monomers.
    - MolscrubProtonation: General-purpose molscrub protonation using its RDKit reaction tables.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, Mapping, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem.rdchem import BondType

try:
    from molscrub import AcidBaseConjugator
except Exception:  
    AcidBaseConjugator = None  # type: ignore[assignment]

from .constants import (
    AA_TITRATABLE_H_PKA,
    AA_TITRATABLE_H_SITE,
    NUCLEOBASE_OVERLAY_HEAVY_ATOMS_BY_BASE,
    NT_RESIDUE_H_PKA,
    NT_RESIDUE_H_SITE,
    NT_TITRATABLE_H_PKA,
    NT_TITRATABLE_H_SITE,
)
from .geometry import ccd_like_h_base, next_unique_ccd_atom_name
from .models import CCDCompound
from .utils import normalize_ccd_atom_name


# BASE CLASS

class ProtonationStateBuilder:
    """
    Shared helpers for manipulating protonation states on RDKit RWMol
    objects while keeping CCD atom names and formal charges consistent.
    """

    @staticmethod
    def _normalize_ccd_name(name: str) -> str:
        """Strip quotation marks and return ccd_name in capital letters."""
        return normalize_ccd_atom_name(name).upper()

    @staticmethod
    def _find_atom_by_name(
        mol: Chem.Mol, ccd_name: str, atomic_num: Optional[int] = None
    ) -> Optional[int]:
        """Search an RDKit molecule for an atom with a specific CCD atom name and return the atom index."""
        target = ProtonationStateBuilder._normalize_ccd_name(ccd_name) # atom name in ccd
        for a in mol.GetAtoms():
            if not a.HasProp("ccd_name"):
                continue
            if ProtonationStateBuilder._normalize_ccd_name(a.GetProp("ccd_name")) != target:
                continue
            if atomic_num is not None and a.GetAtomicNum() != atomic_num:
                continue
            return int(a.GetIdx())
        return None

    @staticmethod
    def _has_hydrogen_named(mol: Chem.Mol, h_name: str) -> bool:
        return (
            ProtonationStateBuilder._find_atom_by_name(mol, h_name, atomic_num=1) is not None
        )

    @staticmethod
    def _remove_hydrogen_adjust_charge(rw: Chem.RWMol, h_name: str) -> bool:
        """Remove a named hydrogen and decrement its heavy-atom neighbour's charge."""
        h_idx = ProtonationStateBuilder._find_atom_by_name(rw, h_name, atomic_num=1)
        if h_idx is None:
            return False
        h_atom = rw.GetAtomWithIdx(h_idx)
        heavy_neighbors = [n for n in h_atom.GetNeighbors() if n.GetAtomicNum() != 1]
        if not heavy_neighbors:
            return False
        heavy = rw.GetAtomWithIdx(heavy_neighbors[0].GetIdx())
        heavy.SetFormalCharge(int(heavy.GetFormalCharge()) - 1)
        rw.RemoveAtom(h_idx)
        return True

    @staticmethod
    def _add_hydrogen_adjust_charge(
        rw: Chem.RWMol, h_name: str, heavy_name: str
    ) -> bool:
        """Add a named hydrogen to heavy_name and increment the heavy atom's charge."""
        if ProtonationStateBuilder._has_hydrogen_named(rw, h_name):
            return True
        heavy_idx = ProtonationStateBuilder._find_atom_by_name(rw, heavy_name)
        if heavy_idx is None:
            return False
        heavy = rw.GetAtomWithIdx(heavy_idx)
        if heavy.GetAtomicNum() == 1:
            return False

        h_atom = Chem.Atom(1)
        h_atom.SetNoImplicit(True)
        h_idx = rw.AddAtom(h_atom)
        rw.GetAtomWithIdx(h_idx).SetProp("ccd_name", normalize_ccd_atom_name(h_name))
        rw.AddBond(heavy_idx, h_idx, BondType.SINGLE)
        heavy.SetFormalCharge(int(heavy.GetFormalCharge()) + 1)
        return True

    @staticmethod
    def _finalize_noh_state(mol_h: Chem.Mol) -> Optional[Tuple[Chem.Mol, str]]:
        """Sanitize, remove hydrogens, and return canonical no-H state data."""
        try:
            Chem.SanitizeMol(mol_h)
        except Exception:
            return None

        mol_no_h = Chem.RemoveHs(Chem.Mol(mol_h))
        try:
            Chem.SanitizeMol(mol_no_h)
        except Exception:
            return None

        smiles_can = Chem.MolToSmiles(
            mol_no_h, isomericSmiles=True, canonical=True
        )
        return (mol_no_h, smiles_can) if smiles_can else None


# AMINO ACID BUILDER

class AminoAcidProtonationBuilder(ProtonationStateBuilder):
    """Protonation states for the 20 standard amino acids via pKa model."""

    @staticmethod
    def get_hydrogen_pkas(ccd_id: str) -> Dict[str, float]:
        """Return all H pKa values applicable to the given amino acid."""
        return dict(AA_TITRATABLE_H_PKA.get(ccd_id.upper(), {}))

    @staticmethod
    def get_hydrogen_sites(ccd_id: str) -> Dict[str, str]:
        """Return the H-name → heavy-atom-name map for protonatable sites."""
        return dict(AA_TITRATABLE_H_SITE.get(ccd_id.upper(), {}))

    @staticmethod
    def build_state(
        comp: CCDCompound,
        mol_ccd: Chem.Mol,
        pH: float,
        logger: Optional[logging.Logger] = None,
    ) -> Optional[Tuple[Chem.Mol, str]]:
        """
        Build the amino-acid protonation state at pH.
        Returns (mol_noH, canonical_smiles) or None on failure.
        """
        rw = Chem.RWMol(Chem.Mol(mol_ccd))
        pkas = AminoAcidProtonationBuilder.get_hydrogen_pkas(comp.ccd_id)
        sites = AminoAcidProtonationBuilder.get_hydrogen_sites(comp.ccd_id)

        for h_name, pka in pkas.items():
            keep_h = float(pH) <= float(pka)
            if keep_h:
                heavy_name = sites.get(h_name)
                if heavy_name:
                    AminoAcidProtonationBuilder._add_hydrogen_adjust_charge(
                        rw, h_name, heavy_name
                    )
            else:
                AminoAcidProtonationBuilder._remove_hydrogen_adjust_charge(rw, h_name)

        return AminoAcidProtonationBuilder._finalize_noh_state(rw.GetMol())


# NUCLEOTIDE BUILDER

class NucleotideProtonationBuilder(ProtonationStateBuilder):
    """Protonation states for RNA/DNA nucleotide monomers via pKa model."""

    @staticmethod
    def get_hydrogen_pkas(ccd_id: str) -> Dict[str, float]:
        """Return all H pKa values applicable to the given nucleotide."""
        return dict(NT_TITRATABLE_H_PKA.get(ccd_id.upper(), {}))

    @staticmethod
    def get_hydrogen_sites(ccd_id: str) -> Dict[str, str]:
        """Return the H-name → heavy-atom-name map for protonatable nucleotide sites."""
        return dict(NT_TITRATABLE_H_SITE.get(ccd_id.upper(), {}))

    @staticmethod
    def build_state(
        comp: CCDCompound,
        mol_ccd: Chem.Mol,
        pH: float,
        logger: Optional[logging.Logger] = None,
    ) -> Optional[Tuple[Chem.Mol, str]]:
        """
        Build the nucleotide protonation state at *pH*.

        Returns (mol_noH, canonical_smiles) or None on failure.
        """
        rw = Chem.RWMol(Chem.Mol(mol_ccd))
        pkas = NucleotideProtonationBuilder.get_hydrogen_pkas(comp.ccd_id)
        sites = NucleotideProtonationBuilder.get_hydrogen_sites(comp.ccd_id)

        for h_name, pka in pkas.items():
            keep_h = float(pH) <= float(pka)
            if keep_h:
                heavy_name = sites.get(h_name)
                if heavy_name:
                    NucleotideProtonationBuilder._add_hydrogen_adjust_charge(
                        rw, h_name, heavy_name
                    )
            else:
                NucleotideProtonationBuilder._remove_hydrogen_adjust_charge(rw, h_name)

        return NucleotideProtonationBuilder._finalize_noh_state(rw.GetMol())


class NucleobaseProtonationOverlay(ProtonationStateBuilder):
    """
    Override only purine/pyrimidine protonation after a general backend run.
    The overlay builds a base-only nucleotide pKa reference from the original
    CCD molecule, then copies hydrogen-count and formal-charge state for the
    nucleobase atoms onto a molscrub result.  Non-base atoms stay exactly as
    molscrub produced them.
    """

    @dataclasses.dataclass
    class Result:
        ok: bool
        mol_noH: Optional[Chem.Mol] = None
        canonical_smiles: Optional[str] = None
        error_kind: Optional[str] = None

    @staticmethod
    def _base_hydrogen_pkas(base_id: str) -> Dict[str, float]:
        """Return the pKa values for the hydrogens that belong to the nucleobase-only overlay."""
        base_up = base_id.upper()
        sites = NucleobaseProtonationOverlay._base_hydrogen_sites(base_up)
        residue_pkas = NT_RESIDUE_H_PKA.get(base_up, {})
        return {
            h_name: pka
            for h_name, pka in residue_pkas.items()
            if h_name in sites
        }

    @staticmethod
    def _base_hydrogen_sites(base_id: str) -> Dict[str, str]:
        base_up = base_id.upper()
        overlay_atoms = NUCLEOBASE_OVERLAY_HEAVY_ATOMS_BY_BASE.get(base_up, set())
        residue_sites = NT_RESIDUE_H_SITE.get(base_up, {})
        return {
            h_name: heavy_name
            for h_name, heavy_name in residue_sites.items()
            if heavy_name in overlay_atoms
        }

    @staticmethod
    def _add_site_hydrogen_adjust_charge(
        rw: Chem.RWMol, h_name: str, heavy_name: str
    ) -> bool:
        heavy_idx = NucleobaseProtonationOverlay._find_atom_by_name(rw, heavy_name)
        if heavy_idx is None:
            return False

        heavy = rw.GetAtomWithIdx(heavy_idx)
        if heavy.GetAtomicNum() == 1:
            return False
        if heavy.GetTotalNumHs(includeNeighbors=True) > 0:
            return True

        used_names = {
            NucleobaseProtonationOverlay._normalize_ccd_name(a.GetProp("ccd_name"))
            for a in rw.GetAtoms()
            if a.HasProp("ccd_name")
        }
        h_ccd_name = normalize_ccd_atom_name(h_name)
        if NucleobaseProtonationOverlay._normalize_ccd_name(h_name) in used_names:
            h_ccd_name = next_unique_ccd_atom_name(
                ccd_like_h_base(normalize_ccd_atom_name(heavy_name)),
                used_names,
                set(),
            )

        h_atom = Chem.Atom(1)
        h_atom.SetNoImplicit(True)
        h_idx = rw.AddAtom(h_atom)
        rw.GetAtomWithIdx(h_idx).SetProp("ccd_name", h_ccd_name)
        rw.AddBond(heavy_idx, h_idx, BondType.SINGLE)
        heavy.SetFormalCharge(int(heavy.GetFormalCharge()) + 1)
        return True

    @staticmethod
    def _remove_site_hydrogen_adjust_charge(
        rw: Chem.RWMol, h_name: str, heavy_name: str
    ) -> bool:
        heavy_idx = NucleobaseProtonationOverlay._find_atom_by_name(rw, heavy_name)
        if heavy_idx is None:
            return False

        heavy = rw.GetAtomWithIdx(heavy_idx)
        h_idx = None
        target_h_name = NucleobaseProtonationOverlay._normalize_ccd_name(h_name)
        for neighbor in heavy.GetNeighbors():
            if neighbor.GetAtomicNum() != 1:
                continue
            if (
                neighbor.HasProp("ccd_name")
                and NucleobaseProtonationOverlay._normalize_ccd_name(
                    neighbor.GetProp("ccd_name")
                ) == target_h_name
            ):
                h_idx = neighbor.GetIdx()
                break

        if h_idx is None:
            h_neighbors = [n for n in heavy.GetNeighbors() if n.GetAtomicNum() == 1]
            if h_neighbors:
                h_idx = h_neighbors[0].GetIdx()

        if h_idx is not None:
            heavy.SetFormalCharge(int(heavy.GetFormalCharge()) - 1)
            rw.RemoveAtom(h_idx)
            return True

        if heavy.GetTotalNumHs(includeNeighbors=True) > 0:
            heavy.SetFormalCharge(int(heavy.GetFormalCharge()) - 1)
            heavy.SetNumExplicitHs(max(int(heavy.GetNumExplicitHs()) - 1, 0))
            heavy.SetNoImplicit(True)
            return True
        return False

    @staticmethod
    def _build_reference_base_state(
        mol_ccd: Chem.Mol,
        base_id: str,
        pH: float,
    ) -> Optional[Chem.Mol]:
        rw = Chem.RWMol(Chem.Mol(mol_ccd))
        pkas = NucleobaseProtonationOverlay._base_hydrogen_pkas(base_id)
        sites = NucleobaseProtonationOverlay._base_hydrogen_sites(base_id)

        for h_name, pka in pkas.items():
            keep_h = float(pH) <= float(pka)
            heavy_name = sites.get(h_name)
            if not heavy_name:
                continue
            if keep_h:
                NucleobaseProtonationOverlay._add_site_hydrogen_adjust_charge(
                    rw, h_name, heavy_name
                )
            else:
                NucleobaseProtonationOverlay._remove_site_hydrogen_adjust_charge(
                    rw, h_name, heavy_name
                )

        mH = rw.GetMol()
        try:
            Chem.SanitizeMol(mH)
        except Exception:
            return None

        m_noH = Chem.RemoveHs(Chem.Mol(mH))
        try:
            Chem.SanitizeMol(m_noH)
        except Exception:
            return None
        return m_noH

    @staticmethod
    def _find_atom_by_name_or_origin(
        mol: Chem.Mol,
        ccd_name: str,
    ) -> Optional[Chem.Atom]:
        target = NucleobaseProtonationOverlay._normalize_ccd_name(ccd_name)
        for atom in mol.GetAtoms():
            if atom.HasProp("ccd_name"):
                atom_name = atom.GetProp("ccd_name")
                if NucleobaseProtonationOverlay._normalize_ccd_name(atom_name) == target:
                    return atom
        return None

    @staticmethod
    def _copy_atom_protonation_state(src: Chem.Atom, dst: Chem.Atom) -> None:
        dst.SetIsAromatic(bool(src.GetIsAromatic()))
        dst.SetFormalCharge(int(src.GetFormalCharge()))
        dst.SetNumExplicitHs(int(src.GetNumExplicitHs()))
        dst.SetNoImplicit(bool(src.GetNoImplicit()))

    @staticmethod
    def _copy_internal_bond_state(
        src_mol: Chem.Mol,
        dst_mol: Chem.Mol,
        atom_pairs: Mapping[str, Tuple[Chem.Atom, Chem.Atom]],
    ) -> None:
        """Copy bond orders/aromatic flags for bonds wholly inside the overlay."""
        names = sorted(atom_pairs)
        for i, name_i in enumerate(names):
            src_i, dst_i = atom_pairs[name_i]
            for name_j in names[i + 1:]:
                src_j, dst_j = atom_pairs[name_j]
                src_bond = src_mol.GetBondBetweenAtoms(
                    src_i.GetIdx(), src_j.GetIdx()
                )
                dst_bond = dst_mol.GetBondBetweenAtoms(
                    dst_i.GetIdx(), dst_j.GetIdx()
                )
                if src_bond is None or dst_bond is None:
                    continue
                dst_bond.SetBondType(src_bond.GetBondType())
                dst_bond.SetIsAromatic(bool(src_bond.GetIsAromatic()))
                dst_bond.SetIsConjugated(bool(src_bond.GetIsConjugated()))

    @staticmethod
    def apply(
        mol_in: Chem.Mol,
        mol_ccd: Chem.Mol,
        base_id: str,
        pH: float,
    ) -> "NucleobaseProtonationOverlay.Result":
        """
        Return mol_in with nucleobase protonation replaced by the pKa model.
        The destination molecule is expected to carry CCD atom names.
        """
        base_up = base_id.upper()
        overlay_atoms: Set[str] = NUCLEOBASE_OVERLAY_HEAVY_ATOMS_BY_BASE.get(
            base_up, set()
        )
        required_site_atoms = set(
            NucleobaseProtonationOverlay._base_hydrogen_sites(base_up).values()
        )
        if not overlay_atoms or not required_site_atoms:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_unknown_base",
            )

        reference = NucleobaseProtonationOverlay._build_reference_base_state(
            mol_ccd, base_up, pH
        )
        if reference is None:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_reference_failed",
            )

        mol = Chem.Mol(mol_in)
        missing_overlay_atoms = []
        copied = 0
        copied_atom_pairs: Dict[str, Tuple[Chem.Atom, Chem.Atom]] = {}
        for atom_name in sorted(overlay_atoms):
            src = NucleobaseProtonationOverlay._find_atom_by_name_or_origin(
                reference, atom_name
            )
            dst = NucleobaseProtonationOverlay._find_atom_by_name_or_origin(
                mol, atom_name
            )
            if src is None or dst is None:
                missing_overlay_atoms.append(atom_name)
                continue
            NucleobaseProtonationOverlay._copy_atom_protonation_state(src, dst)
            copied_atom_pairs[atom_name] = (src, dst)
            copied += 1

        if missing_overlay_atoms:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_atom_missing",
            )
        if copied == 0:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_no_atoms_copied",
            )

        NucleobaseProtonationOverlay._copy_internal_bond_state(
            reference, mol, copied_atom_pairs
        )

        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
        except Exception:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_sanitize_failed",
            )

        smiles_can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if not smiles_can:
            return NucleobaseProtonationOverlay.Result(
                ok=False,
                error_kind="nucleobase_overlay_empty_canonical_smiles",
            )
        return NucleobaseProtonationOverlay.Result(
            ok=True,
            mol_noH=mol,
            canonical_smiles=smiles_can,
        )

# MOLSCRUB PROTONATION

class MolscrubProtonation:
    """Deterministic protonation via molscrub's acid/base reaction tables."""

    @dataclasses.dataclass
    class Result:
        """Molscrub protonation result."""

        ok: bool
        mol_noH: Optional[Chem.Mol] = None
        canonical_smiles: Optional[str] = None
        error_kind: Optional[str] = None

    @dataclasses.dataclass
    class InputTemplate:
        """Prepared molscrub input molecule with atom-origin metadata."""

        ok: bool
        mol_noH: Optional[Chem.Mol] = None
        canonical_smiles: Optional[str] = None
        error_kind: Optional[str] = None

    _CONJUGATOR: Optional["AcidBaseConjugator"] = None # type: ignore
    _CONJUGATOR_ERROR: Optional[str] = None

    @classmethod
    def _conjugator(cls) -> Optional["AcidBaseConjugator"]: # type: ignore
        if AcidBaseConjugator is None:
            cls._CONJUGATOR_ERROR = "import_failed"
            return None
        if cls._CONJUGATOR is None:
            try:
                cls._CONJUGATOR = AcidBaseConjugator.from_default_data_files()
                cls._CONJUGATOR_ERROR = None
            except Exception as exc:
                cls._CONJUGATOR_ERROR = type(exc).__name__
                return None
        return cls._CONJUGATOR

    @classmethod
    def available(cls) -> bool:
        """Return whether molscrub and its default pKa data can be loaded."""
        return cls._conjugator() is not None

    @classmethod
    def unavailable_reason(cls) -> str:
        """Return a compact reason from the latest molscrub availability check."""
        cls._conjugator()
        return cls._CONJUGATOR_ERROR or "unknown"

    @staticmethod
    def prepare_input_template(mol_in: Chem.Mol) -> "MolscrubProtonation.InputTemplate":
        """
        Return the exact heavy-atom template passed into molscrub reactions.
        The returned molecule has hydrogens removed, is sanitized, and carries
        ccd_origin_idx on every heavy atom.
        Protonation uses this same helper so visual-debug input checkpoints
        cannot diverge from the real reaction input.
        """
        try:
            mol = Chem.RemoveHs(Chem.Mol(mol_in), sanitize=False)
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                return MolscrubProtonation.InputTemplate(
                    ok=False,
                    error_kind="rdkit_input_sanitize_failed",
                )

            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 1:
                    continue
                atom.SetIntProp("ccd_origin_idx", int(atom.GetIdx()))

            canonical_smiles = Chem.MolToSmiles(
                mol, isomericSmiles=True, canonical=True
            )
            if not canonical_smiles:
                return MolscrubProtonation.InputTemplate(
                    ok=False,
                    error_kind="empty_input_canonical_smiles",
                )

            return MolscrubProtonation.InputTemplate(
                ok=True,
                mol_noH=mol,
                canonical_smiles=canonical_smiles,
            )
        except Exception:
            return MolscrubProtonation.InputTemplate(
                ok=False,
                error_kind="molscrub_input_template_exception",
            )

    @staticmethod
    def protonate(
        mol_in: Chem.Mol,
        pH: float,
    ) -> "MolscrubProtonation.Result":
        """
        Apply molscrub acid/base corrections and return one state for pH.
        molscrub's native API can return both states when pH == pKa.  
        This wrapper instead applies a deterministic choice per reaction:
            - pH <= pKa  -> protonated side of the reaction
            - pH > pKa   -> deprotonated side of the reaction
        """
        conjugator = MolscrubProtonation._conjugator()
        if conjugator is None:
            return MolscrubProtonation.Result(ok=False, error_kind="molscrub_unavailable")
        try:
            input_template = MolscrubProtonation.prepare_input_template(mol_in)
            if not input_template.ok or input_template.mol_noH is None:
                return MolscrubProtonation.Result(
                    ok=False,
                    error_kind=input_template.error_kind or "molscrub_input_template_failed",
                )

            mol = input_template.mol_noH
            for reaction in conjugator.pka_reactions:
                chosen_rxn = (
                    reaction["rxn_gain_h"]
                    if float(pH) <= float(reaction["pka"])
                    else reaction["rxn_lose_h"]
                )
                product = Chem.Mol(mol)
                if chosen_rxn is not None:
                    product = _convert_exhaustive_safe(product, chosen_rxn)
                mol = product

            mol_no_h = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
            try:
                Chem.SanitizeMol(mol_no_h)
            except Exception:
                return MolscrubProtonation.Result(
                    ok=False,
                    error_kind="rdkit_noh_sanitize_failed",
                )

            smiles_can = Chem.MolToSmiles(
                mol_no_h, isomericSmiles=True, canonical=True
            )
            if not smiles_can:
                return MolscrubProtonation.Result(
                    ok=False,
                    error_kind="empty_canonical_smiles",
                )
            return MolscrubProtonation.Result(
                ok=True,
                mol_noH=mol_no_h,
                canonical_smiles=smiles_can,
            )
        except Exception:
            return MolscrubProtonation.Result(ok=False, error_kind="molscrub_exception")


def _convert_exhaustive_safe(mol: Chem.Mol, rxn) -> Chem.Mol:
    """
    Apply a molscrub reaction exhaustively while preserving the input on failure.

    This mirrors molscrub's own "convert_exhaustive" policy but keeps the
    implementation local so the deterministic single-state wrapper does not
    depend on internal non-exported functions.
    """
    products_list = rxn.RunReactants((mol,), maxProducts=1)
    if len(products_list) == 0:
        return mol
    if len(products_list) != 1:
        raise RuntimeError(
            f"RunReactants(maxProducts=1) returned {len(products_list)} products"
        )
    product = products_list[0][0]
    _propagate_reaction_origin_indices(mol, product)
    try:
        Chem.SanitizeMol(product)
    except (Chem.AtomValenceException, Chem.KekulizeException):
        return mol
    return _convert_exhaustive_safe(product, rxn)


def _propagate_reaction_origin_indices(reactant: Chem.Mol, product: Chem.Mol) -> None:
    """
    Carry original CCD atom indices through an RDKit reaction product.

    RDKit product old_mapno values come from the reaction SMARTS map labels,
    not from the atom-map numbers already present on the reactant molecule.  The
    stable link back to the immediate reactant is react_atom_idx; each
    intermediate reactant carries ccd_origin_idx so recursive reactions keep
    the original CCD lineage.
    """
    for atom in product.GetAtoms():
        if not atom.HasProp("react_atom_idx"):
            continue
        try:
            react_idx = int(atom.GetProp("react_atom_idx"))
        except Exception:
            continue
        if react_idx < 0 or react_idx >= reactant.GetNumAtoms():
            continue
        source = reactant.GetAtomWithIdx(react_idx)
        if source.HasProp("ccd_origin_idx"):
            try:
                atom.SetIntProp("ccd_origin_idx", int(source.GetProp("ccd_origin_idx")))
            except Exception:
                pass
