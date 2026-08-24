"""
Processing route classification for CCD compounds.
This module centralizes the logic that decides whether a compound should use a
fixed CCD-derived state, the standard pH model, a standard biopolymer pKa table,
or a biopolymer-like overlay.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Optional

from .constants import (
    METALS,
    METAL_LIKE_ELEMENTS,
    NUCLEOBASE_ONLY_OVERLAY_BASE_BY_ID,
    STANDARD_AMINO_ACIDS,
    STANDARD_NUCLEOTIDES,
)
from .models import CCDCompound
from .utils import count_heavy_atoms, normalize_element_symbol


class ProcessingRouteKind(str, Enum):
    CCD_DIRECT_FIXED = "ccd_direct_fixed"
    STANDARD_PH_MODEL = "standard_ph_model"
    BIOPOLYMER_PKA = "biopolymer_pka"
    BIOPOLYMER_LIKE_PH_MODEL = "biopolymer_like_ph_model"


class ProcessingRecoveryKind(str, Enum):
    CCD_DIRECT_AFTER_NO_PROTONATION_STATES = "ccd_direct_after_no_protonation_states"
    CCD_DIRECT_AFTER_SANITIZE_FAILURE = "ccd_direct_after_sanitize_failure"


class FixedCCDReason(str, Enum):
    SINGLE_HEAVY_ATOM = "single_heavy_atom"
    NO_BONDS = "no_bonds"
    METAL_OR_METALLOID_ONLY = "metal_or_metalloid_only"
    METAL_COORDINATION_CLUSTER = "metal_coordination_cluster"


class BiopolymerPkaKind(str, Enum):
    AMINO_ACID = "amino_acid"
    NUCLEOTIDE = "nucleotide"


@dataclasses.dataclass(frozen=True) # Immutable after creation
class ProcessingRoute:
    kind: ProcessingRouteKind
    engine_label: str
    fixed_reason: Optional[FixedCCDReason] = None
    pka_kind: Optional[BiopolymerPkaKind] = None
    overlay_base: Optional[str] = None

    @property
    def requires_molscrub(self) -> bool:
        return self.kind in {
            ProcessingRouteKind.STANDARD_PH_MODEL,
            ProcessingRouteKind.BIOPOLYMER_LIKE_PH_MODEL,
            # Amino acids and nucleotides do not use Molscrub
        }

    @property
    def is_fixed_ccd(self) -> bool:
        return self.kind == ProcessingRouteKind.CCD_DIRECT_FIXED


def _heavy_element_symbols(comp: CCDCompound) -> list[str]:
    """Returns a list of the compound's non-hydrogen element symbols"""
    symbols: list[str] = []
    for atom in comp.atoms.values():
        symbol = normalize_element_symbol(atom.element)
        if not symbol or symbol in {"H", "*"}:
            continue
        symbols.append(symbol.upper())
    return symbols


def _has_metal_coordination_bond(comp: CCDCompound) -> bool:
    element_by_atom = {
        atom_id: normalize_element_symbol(atom.element).upper()
        for atom_id, atom in comp.atoms.items()
    }
    for bond in comp.bonds:
        e1 = element_by_atom.get(bond.atom_id_1, "")
        e2 = element_by_atom.get(bond.atom_id_2, "")
        if (e1 in METALS and e2 not in METALS | {"", "H"}) or (
            e2 in METALS and e1 not in METALS | {"", "H"}
        ):
            return True
    return False


def _carbon_count(comp: CCDCompound) -> int:
    return sum(
        1
        for atom in comp.atoms.values()
        if normalize_element_symbol(atom.element).upper() == "C"
    )


def classify_fixed_ccd_reason(comp: CCDCompound) -> Optional[FixedCCDReason]:
    """ Return why comp should use a fixed CCD-derived state, if applicable"""
    if count_heavy_atoms(comp) == 1:
        return FixedCCDReason.SINGLE_HEAVY_ATOM

    if not comp.bonds:
        return FixedCCDReason.NO_BONDS

    heavy_symbols = _heavy_element_symbols(comp)
    if heavy_symbols and all(symbol in METAL_LIKE_ELEMENTS for symbol in heavy_symbols):
        return FixedCCDReason.METAL_OR_METALLOID_ONLY

    return None


def fixed_ccd_engine_label(reason: FixedCCDReason) -> str:
    if reason == FixedCCDReason.SINGLE_HEAVY_ATOM:
        return "fixed_ccd_single_atom"
    if reason == FixedCCDReason.METAL_OR_METALLOID_ONLY:
        return "fixed_ccd_metal_only"
    if reason == FixedCCDReason.METAL_COORDINATION_CLUSTER:
        return "fixed_ccd_metal_coordination_cluster"
    return "fixed_ccd_no_bonds"


def classify_processing_route(comp: CCDCompound) -> ProcessingRoute:
    fixed_reason = classify_fixed_ccd_reason(comp)
    if fixed_reason is not None:
        return ProcessingRoute(
            kind=ProcessingRouteKind.CCD_DIRECT_FIXED,
            engine_label=fixed_ccd_engine_label(fixed_reason),
            fixed_reason=fixed_reason,
        )

    if comp.ccd_id in STANDARD_AMINO_ACIDS:
        return ProcessingRoute(
            kind=ProcessingRouteKind.BIOPOLYMER_PKA,
            engine_label="amino_acid_pka",
            pka_kind=BiopolymerPkaKind.AMINO_ACID,
        )

    if comp.ccd_id in STANDARD_NUCLEOTIDES:
        return ProcessingRoute(
            kind=ProcessingRouteKind.BIOPOLYMER_PKA,
            engine_label="nucleotide_pka",
            pka_kind=BiopolymerPkaKind.NUCLEOTIDE,
        )

    overlay_base = NUCLEOBASE_ONLY_OVERLAY_BASE_BY_ID.get(comp.ccd_id)
    if overlay_base:
        return ProcessingRoute(
            kind=ProcessingRouteKind.BIOPOLYMER_LIKE_PH_MODEL,
            engine_label="molscrub_with_nucleobase_overlay",
            overlay_base=overlay_base,
        )

    if _carbon_count(comp) <= 1 and _has_metal_coordination_bond(comp):
        return ProcessingRoute(
            kind=ProcessingRouteKind.CCD_DIRECT_FIXED,
            engine_label=fixed_ccd_engine_label(FixedCCDReason.METAL_COORDINATION_CLUSTER),
            fixed_reason=FixedCCDReason.METAL_COORDINATION_CLUSTER,
        )

    return ProcessingRoute(
        kind=ProcessingRouteKind.STANDARD_PH_MODEL,
        engine_label="molscrub",
    )


def route_family_for_report(route_kind: str) -> str:
    if route_kind == ProcessingRouteKind.BIOPOLYMER_PKA.value:
        return "standard_biopolymer_path"
    if route_kind == ProcessingRouteKind.BIOPOLYMER_LIKE_PH_MODEL.value:
        return "biopolymer_like_path"
    if route_kind == ProcessingRouteKind.CCD_DIRECT_FIXED.value:
        return "ccd_direct_fixed_path"
    if route_kind == ProcessingRouteKind.STANDARD_PH_MODEL.value:
        return "general_path"
    return "other_path"
