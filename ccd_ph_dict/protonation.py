"""
Protonation-state builders.
Protonation uses pKasso with MolGpKa for general compounds and retains the
existing CCD-specific biopolymer models:
    - AminoAcidProtonationBuilder: Deterministic pKa-model for the 20 standard amino acids.
    - NucleotideProtonationBuilder: Deterministic pKa-model for RNA/DNA nucleotide monomers.
"""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import multiprocessing
import os
import signal
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from math import ceil
from multiprocessing.util import Finalize
from threading import Lock, get_ident
from time import monotonic
from typing import Callable, Dict, Generator, Iterator, Mapping, Optional, Set, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom
from rdkit.Chem.rdchem import BondType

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
    nucleobase atoms onto the pKasso result.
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
    def _find_overlay_atom_by_name(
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
            src = NucleobaseProtonationOverlay._find_overlay_atom_by_name(
                reference, atom_name
            )
            dst = NucleobaseProtonationOverlay._find_overlay_atom_by_name(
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

class PKassoPredictionError(RuntimeError):
    """pKasso signalled that it returned its input instead of a prediction."""


class PKassoScanTimeout(TimeoutError):
    """The compound exhausted its pKasso scan budget."""


class _PKassoWarnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        # Report any resulting embedding or reconstruction failure separately.
        if (
            record.levelno == logging.WARNING
            and record.msg == "Removed incompatible atom stereochemistry at atom map indices %s."
        ):
            return
        self.messages.append(record.getMessage())


_PKASSO_EMBEDDING_LOCK = Lock()
_PKASSO_SCAN_TIMEOUT_SECONDS = 120
PKASSO_TOP_FRACTION = 1.0 - 1e-12


def _pkasso_seconds_remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise PKassoScanTimeout
    return remaining


def _can_embed_within_pkasso_budget(mol: Chem.Mol, deadline: float) -> bool:
    mol_h = Chem.AddHs(Chem.Mol(mol))
    # RDKit embeds fragments separately. Refresh the shared budget for each one.
    for fragment in Chem.GetMolFrags(mol_h, asMols=True, sanitizeFrags=False):
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = 1
        params.useRandomCoords = True
        params.timeout = ceil(_pkasso_seconds_remaining(deadline))
        params.trackFailures = True
        with rdBase.BlockLogs():
            result = rdDistGeom.EmbedMolecule(fragment, params)
        if params.GetFailureCounts()[int(rdDistGeom.EmbedFailureCauses.EXCEEDED_TIMEOUT)]:
            raise PKassoScanTimeout
        if result != 0:
            return False
    return True


@contextmanager
def _cache_pkasso_embedding(
    cache: dict[bytes, bool], deadline: float,
) -> Generator[None, None, None]:
    """Reuse fixed-seed embedding checks within the shared scan budget."""
    from pkasso import main as pkasso_main

    # pKasso exposes no cache hook. Restore its private validator before yielding
    # a scan result, and serialize access if two project scans share a process.
    with _PKASSO_EMBEDDING_LOCK:
        check_embedding = getattr(pkasso_main, "_can_embed_with_stereochemistry", None)
        if check_embedding is None:
            yield
            return

        scan_thread = get_ident()

        def cached_check(mol: Chem.Mol) -> bool:
            if get_ident() != scan_thread:
                return check_embedding(mol)
            key = mol.ToBinary(Chem.PropertyPickleOptions.AllProps)
            if key not in cache:
                cache[key] = _can_embed_within_pkasso_budget(mol, deadline)
            return cache[key]

        pkasso_main._can_embed_with_stereochemistry = cached_check
        try:
            yield
        finally:
            pkasso_main._can_embed_with_stereochemistry = check_embedding


def select_pkasso_state(
    smiles: tuple[str, ...], mols: tuple[Chem.Mol, ...],
) -> tuple[str, Chem.Mol, float, list[str]]:
    """Choose the canonical isomeric SMILES that sorts first within the top population band."""
    candidates = []
    for form, molecule in zip(smiles, mols, strict=True):
        # pKasso stores the population before renormalizing the exported set.
        population = float(molecule.GetProp("Probability"))
        if not 0.0 < population <= 1.0 + 1e-12:
            raise ValueError(f"invalid microstate population: {population}")
        candidates.append((population, form, molecule))
    if not candidates:
        raise ValueError("pKasso returned no predicted states")
    minimum = max(value for value, _, _ in candidates) * PKASSO_TOP_FRACTION
    tied = [state for state in candidates if state[0] >= minimum]
    population, chosen, molecule = min(tied, key=lambda state: (state[1], -state[0]))
    alternatives = sorted({form for _, form, _ in tied if form != chosen})
    return chosen, molecule, population, alternatives


def pkasso_scan_reader(
    mol: Chem.Mol, ph_grid: list[float], *, cutoff_export: float = PKASSO_TOP_FRACTION, **options,
):
    """Materialize pH states, retrying an expanded export failure at the exact maximum."""
    from pkasso import scan_pH

    # Keep accepting older validator configs that set the cutoff to exactly 1.
    if PKASSO_TOP_FRACTION < cutoff_export <= 1.0:
        cutoff_export = PKASSO_TOP_FRACTION
    scan = scan_pH(mol, pHs=ph_grid, cutoff_export=cutoff_export, **options)
    strict_scan = None

    def molecule_at(ph: float):
        nonlocal strict_scan
        try:
            return scan.molecule_at(ph)
        except (ValueError, RuntimeError) as exc:
            distribution = scan.microstate_distributions.get(ph)
            if distribution is None:
                raise
            frequencies = distribution.state_freqs
            peak = max(frequencies)
            minimum = peak * cutoff_export
            if not any(minimum <= value < peak for value in frequencies):
                raise
            if strict_scan is None:
                strict_scan = scan_pH(mol, pHs=ph_grid, cutoff_export=1.0, **options)
            result = strict_scan.molecule_at(ph)
            logging.getLogger("pkasso").warning(
                "pH %.1f: used the exact-maximum export after the wider export failed: %s", ph, exc,
            )
            return result

    return molecule_at


def scan_with_pkasso(
    mol: Chem.Mol, ph_grid: list[float], warn: Callable[[str], None], *, deadline: float | None = None
) -> Iterator[tuple[float, str, Chem.Mol]]:
    """Yield the predominant state for each pH using MolGpKa."""
    library_logger = logging.getLogger("pkasso")
    handler = _PKassoWarnings()
    level = library_logger.level
    propagate = library_logger.propagate
    library_logger.setLevel(min(library_logger.getEffectiveLevel(), logging.WARNING))
    library_logger.propagate = False
    library_logger.addHandler(handler)
    try:
        if deadline is None:
            deadline = monotonic() + _PKASSO_SCAN_TIMEOUT_SECONDS
        molecule_at = pkasso_scan_reader(
            mol,
            ph_grid,
            model={"molgpka": {}},
            strip_fragments=False,
            tautomer_search=False,
            nthreads=1,
        )
        # pKasso 0.6.5 signals the site-limit fallback only through its logger.
        if any("Returning processed input molecule." in message for message in handler.messages):
            raise PKassoPredictionError("pKasso exceeded its protonation-site limit")
        embedding_cache: dict[bytes, bool] = {}
        for ph in ph_grid:
            try:
                _pkasso_seconds_remaining(deadline)
                with _cache_pkasso_embedding(embedding_cache, deadline):
                    result = molecule_at(float(ph))
                _pkasso_seconds_remaining(deadline)
                smiles, predicted, _, _ = select_pkasso_state(result.smiles, result.mols)
                yield ph, smiles, predicted
            except PKassoScanTimeout as exc:
                raise PKassoScanTimeout(
                    f"pKasso reached its {_PKASSO_SCAN_TIMEOUT_SECONDS}-second scan limit at pH {ph:.1f}"
                ) from exc
            except Exception as exc:
                warn(f"pH {ph:.1f}: {type(exc).__name__}: {exc}")
    finally:
        library_logger.removeHandler(handler)
        library_logger.setLevel(level)
        library_logger.propagate = propagate
        for message in dict.fromkeys(handler.messages):
            warn(message)


_pkasso_pool: ProcessPoolExecutor | None = None
_pkasso_pool_lock = Lock()


def _initialize_pkasso_process(parent_pid: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform == "linux":
        # Stop the scan if the generator kills its worker on Ctrl+C.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) == -1:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "Could not set the pKasso parent-death signal")
        if os.getppid() != parent_pid:
            os._exit(1)


def _run_pkasso_scan(molecule: bytes, ph_grid: list[float], deadline: float):
    warnings = []
    try:
        states = scan_with_pkasso(Chem.Mol(molecule), ph_grid, warnings.append, deadline=deadline)
        outcome = [(ph, smiles, mol.ToBinary(Chem.PropertyPickleOptions.AllProps)) for ph, smiles, mol in states]
    except (PKassoScanTimeout, PKassoPredictionError) as exc:
        outcome = exc
    except Exception as exc:
        outcome = RuntimeError(f"{type(exc).__name__}: {exc}")
    return outcome, warnings


def _stop_pkasso_pool() -> None:
    global _pkasso_pool
    pool, _pkasso_pool = _pkasso_pool, None
    if pool is not None:
        # Python 3.12 has no public API to kill an executor worker.
        for process in list(pool._processes.values()):
            process.kill()
        pool.shutdown(cancel_futures=True)


# A generator worker must close its inner pool before joining its children.
Finalize(None, _stop_pkasso_pool, exitpriority=1)


def scan_with_pkasso_deadline(
    mol: Chem.Mol, ph_grid: list[float], warn: Callable[[str], None]
) -> list[tuple[float, str, Chem.Mol]]:
    """Return a complete scan or raise so the generator can use fixed CCD."""
    global _pkasso_pool
    molecule = mol.ToBinary(Chem.PropertyPickleOptions.AllProps)
    with _pkasso_pool_lock:
        if _pkasso_pool is None:
            _pkasso_pool = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_pkasso_process, initargs=(os.getpid(),),
            )
        deadline = monotonic() + _PKASSO_SCAN_TIMEOUT_SECONDS
        try:
            future = _pkasso_pool.submit(_run_pkasso_scan, molecule, ph_grid, deadline)
            outcome, warnings = future.result(timeout=max(0, deadline - monotonic()))
        except TimeoutError as exc:
            _stop_pkasso_pool()
            raise PKassoScanTimeout(f"pKasso reached its {_PKASSO_SCAN_TIMEOUT_SECONDS:g}-second scan limit") from exc
        except BaseException:
            _stop_pkasso_pool()
            raise

    for warning in warnings:
        warn(warning)
    if isinstance(outcome, Exception):
        raise outcome
    return [(ph, smiles, Chem.Mol(molecule)) for ph, smiles, molecule in outcome]


def validate_pkasso_backend() -> None:
    """Exercise MolGpKa initialization and prediction on a small ampholyte."""
    warnings: list[str] = []
    probe = Chem.MolFromSmiles("NCC(=O)O")
    if not scan_with_pkasso_deadline(probe, [7.0], warnings.append):
        detail = "; ".join(warnings) or "No usable state returned for the startup probe"
        raise PKassoPredictionError(detail)
