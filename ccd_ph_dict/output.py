"""
Output record builders.
Assembles the final JSON dictionaries that are written per compound.  
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from rdkit import Chem

from .constants import (
    DeviationCode,
    ProtonationSource,
)
from .geometry import assign_h_names_ccd_style
from .hbond import compute_charge_summary_from_ccd, compute_formal_charge_atoms_ccd
from .models import CCDCompound
from .pymol_geometry import (
    PyMOLGeometryError,
    _PYMOL_AVAILABLE,
    extract_fixed_ccd_pymol_geometry_and_hbond,
    measure_geometry_from_cif_pymol,
)
from .routing import ProcessingRecoveryKind
from .utils import normalize_ccd_atom_name, state_id_from_text

if TYPE_CHECKING:
    from .processor import CompoundProcessor
    from .visual_debug import VisualDebugSession


# Top-Level Record Assembly

def _remap_state_ids_to_integers(record: dict) -> dict:
    """
    Replace hash-based state IDs with compact per-compound integers.
    States are numbered starting from 1 in the order they appear in the
    states list.  All locations that carry state identifiers are updated 
    in-place.
    """
    # Build old_id → integer mapping in states-list order.
    id_map: Dict[str, int] = {}
    for state in record.get("states", []):
        old_id = state["state_id"]
        if old_id not in id_map:
            id_map[old_id] = len(id_map) + 1  # Ids start from 1

    if not id_map:
        return record

    # 1. states list
    for state in record.get("states", []):
        state["state_id"] = id_map[state["state_id"]]

    # 2. ph_map values
    for key, val in record.get("ph_map", {}).items():
        if val != "none":
            record["ph_map"][key] = id_map[val]

    return record


def make_none_ph_map(pH_grid: List[float]) -> Dict[str, str]:
    """Return a pH map with every value set to "none"."""
    return {f"{pH:.1f}": "none" for pH in pH_grid}


def _state_model_metadata(
    engine: str,
    recovery: Optional[ProcessingRecoveryKind],
) -> Tuple[str, str]:
    """Return (state_model, state_model_note) for output metadata."""
    if recovery is not None or engine.startswith("fixed_ccd"):
        if engine in {"fixed_ccd_single_atom", "fixed_ccd_metal_only"}:
            return (
                "fixed_state_lookup",
                "Fixed CCD ion/metal compound: one CCD-preserved state for all pH values",
            )
        if recovery is not None:
            return (
                "fixed_state_lookup",
                "Direct CCD geometry fallback: one CCD-preserved state for all pH values",
            )
        return (
            "fixed_state_lookup",
            "Fixed CCD compound: one CCD-preserved state for all pH values",
        )

    if engine == "molscrub_with_nucleobase_overlay":
        return (
            "rule_based_state_lookup",
            "molscrub protonation rules are applied to the full molecule, then "
            "nucleobase protonation is replaced by the internal nucleotide pKa model",
        )
    if engine == "molscrub":
        return (
            "rule_based_state_lookup",
            "molscrub protonation rules are applied deterministically to select one form per pH",
        )
    return "rule_based_state_lookup", "Rule-based protonation by pH; deterministic lookup"


def _validate_state_references(states: List[dict], ph_map: Dict[str, str]) -> None:
    """Fail fast when ph_map refers to a state missing from states."""
    state_ids = {state["state_id"] for state in states}
    missing_refs = sorted(
        (pH_key, state_id)
        for pH_key, state_id in ph_map.items()
        if state_id != "none" and state_id not in state_ids
    )
    if not missing_refs:
        return
    details = ", ".join(
        f"pH {pH_key}->{state_id}" for pH_key, state_id in missing_refs
    )
    raise RuntimeError(
        f"ph_map contains state references missing from states: {details}"
    )


# GENERIC OUTPUT RECORD

def make_output_record(
    comp: CCDCompound,
    status: str,
    reason: Optional[str],
    states: List[dict],
    ph_map: Dict[str, str],
    num_discovered_states: int = 0,
    engine: str = "molscrub",
    recovery: Optional[ProcessingRecoveryKind] = None,
) -> dict:
    """
    Assemble the top-level JSON record written per compound.
    The record contains metadata, the list of unique protonation states,
    and the pH map.
    """
    state_model, state_model_note = _state_model_metadata(engine, recovery)

    metadata: dict = {
        "ccd_id": comp.ccd_id,
        "processing_status": status,
        "message": reason,
        "engine": engine,
        "state_model": state_model,
        "state_model_note": state_model_note,
    }
    if num_discovered_states > 0:
        metadata["num_unique_states_observed"] = num_discovered_states
    if recovery is not None:
        metadata["recovery"] = recovery.value

    _validate_state_references(states, ph_map)

    record = {
        "compound_id": comp.ccd_id,
        "metadata": metadata,
        "states": states,
        "ph_map": ph_map,
    }
    return _remap_state_ids_to_integers(record)


# Fixed-State CCD Export

def make_fixed_ccd_output_record(
    comp: CCDCompound,
    pH_grid: List[float],
    engine: str,
    logger: logging.Logger,
    recovery: Optional[ProcessingRecoveryKind] = None,
    visual_debug: Optional["VisualDebugSession"] = None,
) -> dict:
    """
    One-state fixed output using CCD data directly. Fixed records always preserve CCD charges.
    The function also attempts to load the CCD structure through PyMOL to extract hydrogen 
    geometry and donor/acceptor roles.
    """
    logger.info(
        "%s: no protonation-state search; using fixed CCD direct state",
        comp.ccd_id,
    )
    formal_charge, cationic_atoms, anionic_atoms = compute_charge_summary_from_ccd(comp)

    all_h_entries, donors_ccd, acceptors_ccd = (
        extract_fixed_ccd_pymol_geometry_and_hbond(
            comp, logger, visual_debug=visual_debug
        )
    )
    has_direct_info = bool(all_h_entries or donors_ccd or acceptors_ccd)

    if has_direct_info:
        logger.info(
            "%s: fixed CCD PyMOL extraction added direct annotations",
            comp.ccd_id,
        )
    elif not has_direct_info:
        logger.info(
            "%s: fixed CCD PyMOL extraction produced no additional information; "
            "exporting CCD-derived state with geometry annotations empty",
            comp.ccd_id,
        )
        all_h_entries = []
        donors_ccd = []
        acceptors_ccd = []

    state_id = state_id_from_text(f"fixed_ccd_geometry:{comp.ccd_id}")
    protonation_source = ProtonationSource.FIXED_CCD_DIRECT_GEOMETRY
    embed_method = "ccd_direct_pymol" if has_direct_info else None

    ph_map = {f"{pH:.1f}": state_id for pH in pH_grid}
    state_record = {
        "state_id": state_id,
        "smiles_canonical": None,
        "formal_charge": int(formal_charge),
        "hbond_donors": donors_ccd,
        "hbond_acceptors": acceptors_ccd,
        "cationic_atoms": cationic_atoms,
        "anionic_atoms": anionic_atoms,
        "ph_aware": False,
        "protonation_source": protonation_source,
        "selected_conformer_info": {
            "embed_method": embed_method,
            "seed": None,
            "nconf": 0,
        },
        "all_h": all_h_entries,
    }
    return make_output_record(
        comp, "ok", None, states=[state_record], ph_map=ph_map,
        num_discovered_states=1, engine=engine,
        recovery=recovery,
    )


# pH-Aware State Record Assembly

def build_state_records(processor: "CompoundProcessor", engine_name: str) -> dict:
    """Build per-state records for pH-aware processing and assemble the final output."""
    selected_state_ids = _ordered_selected_state_ids(processor)
    processor._visual_debug_final_state_id_by_state_id = {
        state_id: str(index + 1) for index, state_id in enumerate(selected_state_ids)
    }

    state_records = [
        _build_one_state_record(
            processor,
            state_id,
        )
        for state_id in selected_state_ids
    ]

    return make_output_record(
        processor.comp,
        "ok",
        None,
        state_records,
        processor.ph_map,
        num_discovered_states=len(processor.discovered_states),
        engine=engine_name,
    )


def _ordered_selected_state_ids(
    processor: "CompoundProcessor",
) -> List[str]:
    selected_state_ids = []
    seen_state_ids = set()
    for pH in processor.pH_grid:
        state_id = processor.ph_map.get(f"{pH:.1f}")
        if state_id in {None, "none"} or state_id in seen_state_ids:
            continue
        if state_id not in processor.state_cache:
            continue
        selected_state_ids.append(state_id)
        seen_state_ids.add(state_id)

    for state_id in processor.state_cache:
        if state_id not in seen_state_ids:
            selected_state_ids.append(state_id)
            seen_state_ids.add(state_id)
    return selected_state_ids


def _build_one_state_record(
    processor: "CompoundProcessor",
    state_id: str,
) -> dict:
    state_mol = processor.state_cache[state_id]
    smiles = processor.state_smiles[state_id]
    pick = processor._ensure_conformer(state_id)
    final_state_id = processor._visual_debug_final_state_id_by_state_id.get(
        state_id, state_id
    )

    if not state_mol.HasProp("_protonation_source"):
        raise RuntimeError(f"Missing _protonation_source for state {state_id}")
    protonation_source = state_mol.GetProp("_protonation_source")

    donors_ccd = _csv_atom_prop(state_mol, "_hbond_donor_names")
    acceptors_ccd = _csv_atom_prop(state_mol, "_hbond_acceptor_names")
    cationic_atoms, anionic_atoms = compute_formal_charge_atoms_ccd(state_mol)

    if pick is None:
        raise RuntimeError(
            f"Accepted state {state_id} is missing its required conformer"
        )

    molH_visual = pick.molH
    hidx_to_name = assign_h_names_ccd_style(
        molH_visual, processor.ccd_heavy_to_hnames, processor.forbidden_ids
    )
    all_h_entries = _measure_geometry(
        processor,
        molH_visual,
        hidx_to_name,
        state_id,
        final_state_id,
        smiles,
        protonation_source,
        pick.method,
    )
    conformer_info = {
        "embed_method": pick.method,
        "seed": pick.seed,
        "nconf": 1,
    }

    ph_aware = state_mol.HasProp("_ph_aware") and state_mol.GetProp("_ph_aware") == "true"
    export_smiles = smiles
    export_formal_charge = int(Chem.GetFormalCharge(state_mol))
    record = {
        "state_id": state_id,
        "smiles_canonical": export_smiles,
        "formal_charge": export_formal_charge,
        "hbond_donors": donors_ccd,
        "hbond_acceptors": acceptors_ccd,
        "cationic_atoms": cationic_atoms,
        "anionic_atoms": anionic_atoms,
        "ph_aware": ph_aware,
        "protonation_source": protonation_source,
        "selected_conformer_info": conformer_info,
        "all_h": all_h_entries,
    }
    processor.visual_debug.json_note(
        f"state_{final_state_id}_state_record_summary_before_final_id_remap",
        {
            "internal_state_id": state_id,
            "final_json_state_id": final_state_id,
            "smiles_canonical": export_smiles,
            "formal_charge": export_formal_charge,
            "protonation_source": protonation_source,
            "ph_aware": ph_aware,
            "hbond_donors": donors_ccd,
            "hbond_acceptors": acceptors_ccd,
            "cationic_atoms": cationic_atoms,
            "anionic_atoms": anionic_atoms,
            "num_h_geometry_entries": len(all_h_entries),
            "conformer_info": conformer_info,
        },
        state_id=final_state_id,
    )
    return record


def _csv_atom_prop(state_mol: Chem.Mol, prop_name: str) -> List[str]:
    prop_value = state_mol.GetProp(prop_name) if state_mol.HasProp(prop_name) else ""
    if not prop_value:
        return []
    values = {
        normalize_ccd_atom_name(value.strip())
        for value in prop_value.split(",")
        if value.strip()
    }
    return sorted(values)


def _measure_geometry(
    processor: "CompoundProcessor",
    molH_visual: Chem.Mol,
    hidx_to_name: Dict[int, tuple[str, str]],
    state_id: str,
    final_state_id: str,
    smiles: str,
    protonation_source: str,
    conformer_method: str,
) -> List[dict]:
    def emit_rdkit_fallback_checkpoint(reason: str) -> None:
        processor.visual_debug.mol3d(
            f"state_{final_state_id}_rdkit_geometry_fallback",
            molH_visual,
            compound_id=processor.comp.ccd_id,
            metadata={
                "internal_state_id": state_id,
                "final_json_state_id": final_state_id,
                "smiles_canonical": smiles,
                "protonation_source": protonation_source,
                "conformer_method": conformer_method,
                "fallback_reason": reason,
            },
            name_overrides={
                h_idx: h_name for h_idx, (h_name, _) in hidx_to_name.items()
            },
            state_id=final_state_id,
        )

    if not _PYMOL_AVAILABLE:
        processor._warn_deviation(
            DeviationCode.PYMOL_UNAVAILABLE_RDKIT_GEOMETRY,
            "PyMOL is unavailable; using RDKit geometry fallback",
        )
        emit_rdkit_fallback_checkpoint("pymol_unavailable")
        return processor._build_rdkit_geometry_entries(molH_visual, hidx_to_name)

    try:
        entries = measure_geometry_from_cif_pymol(
            molH=molH_visual,
            compound_id=processor.comp.ccd_id,
            state_id=state_id,
            visual_state_id=final_state_id,
            smiles_canonical=smiles,
            protonation_source=protonation_source,
            conformer_method=conformer_method,
            hidx_to_name=hidx_to_name,
            logger=processor.logger,
            visual_debug=processor.visual_debug,
        )
        has_explicit_h = any(atom.GetAtomicNum() == 1 for atom in molH_visual.GetAtoms())
        if has_explicit_h and not entries:
            raise PyMOLGeometryError("PyMOL returned no hydrogen geometry entries")
        return entries
    except PyMOLGeometryError as exc:
        processor._warn_deviation(
            DeviationCode.PYMOL_CMDEXCEPTION_RDKIT_GEOMETRY,
            "PyMOL geometry measurement failed; falling back to RDKit geometry",
        )
        processor.logger.debug(
            "%s %s: PyMOL geometry failure detail: %s",
            processor.comp.ccd_id,
            state_id,
            exc,
        )
        emit_rdkit_fallback_checkpoint("pymol_geometry_failed")
        return processor._build_rdkit_geometry_entries(molH_visual, hidx_to_name)
