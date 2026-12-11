"""Per-compound worker execution for JSON generation."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Dict, List, Mapping, Optional, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem.rdchem import BondType

from .constants import DeviationCode, ProtonationSource
from .models import CCDCompound
from .output import make_fixed_ccd_output_record, make_none_ph_map, make_output_record
from .processor import CompoundProcessor
from .routing import (
    ProcessingRecoveryKind,
    classify_processing_route,
)
from .utils import (
    UnsupportedCCDBondOrderError,
    ccd_bond_type,
    is_hydrogen_symbol,
    normalize_ccd_atom_name,
    normalize_element_symbol,
    state_id_from_smiles,
    state_id_from_text,
)
from .visual_debug import VisualDebugSession


def _keep_rdkit_message(record: logging.LogRecord) -> bool:
    message = record.getMessage().split("] ", 1)[-1]
    return record.levelno != logging.WARNING or message != "unsupported number of radical electrons 4"


def configure_rdkit_logging() -> None:
    """Filter the repeated CXSMILES hashing warning in generator workers."""
    rdBase.LogToPythonLogger()
    logging.getLogger("rdkit").addFilter(_keep_rdkit_message)


class _ListHandler(logging.Handler):
    """Accumulate rendered log records for replay in the main process."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: List[Tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append((record.levelno, record.getMessage()))
        except Exception:
            self.handleError(record)


def _make_worker_logger() -> Tuple[logging.Logger, _ListHandler]:
    logger = logging.getLogger(f"ccd_worker_{os.getpid()}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    handler = _ListHandler()
    logger.addHandler(handler)
    return logger, handler


def build_rdkit_mol_from_ccd(comp: CCDCompound) -> Tuple[Optional[Chem.Mol], Optional[str]]:
    """Build a sanitized RDKit molecule from CCD atoms/bonds."""
    rw = Chem.RWMol()
    ccd_to_idx = {}

    for atom_id, at in comp.atoms.items():
        if not at.element or at.element == "?":
            return None, "missing_element"
        norm_elem = normalize_element_symbol(at.element)
        if not norm_elem:
            return None, f"unknown_element_symbol:{at.element}"
        try:
            if norm_elem == "*":
                atom = Chem.Atom(0)
            else:
                atomic_number = Chem.GetPeriodicTable().GetAtomicNumber(norm_elem)
                if atomic_number <= 0:
                    return None, f"unknown_element_symbol:{at.element}"
                atom = Chem.Atom(int(atomic_number))
        except Exception:
            return None, f"unknown_element_symbol:{at.element}"
        atom.SetFormalCharge(at.charge or 0)
        atom.SetProp("ccd_name", normalize_ccd_atom_name(atom_id))
        ccd_to_idx[atom_id] = rw.AddAtom(atom)

    for bond_row in comp.bonds:
        if bond_row.atom_id_1 not in ccd_to_idx or bond_row.atom_id_2 not in ccd_to_idx:
            return None, "bond_ref_missing_atom"
        try:
            bond_type = ccd_bond_type(bond_row.order, bond_row.aromatic_flag)
        except UnsupportedCCDBondOrderError:
            return None, f"unsupported_bond_order:{bond_row.order}"
        except KeyError:
            return None, f"unknown_bond_order:{bond_row.order}"
        i, j = ccd_to_idx[bond_row.atom_id_1], ccd_to_idx[bond_row.atom_id_2]
        rw.AddBond(i, j, bond_type)
        if bond_type == BondType.AROMATIC:
            bond = rw.GetBondBetweenAtoms(i, j)
            if bond:
                bond.SetIsAromatic(True)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
        Chem.RemoveHs(Chem.Mol(mol))
    except Exception as exc:
        return None, f"sanitize_failed:{type(exc).__name__}"
    mol.SetProp("_charge_source", "ccd")
    return mol, None


@dataclasses.dataclass(slots=True)
class WorkerResult:
    """Everything the main process needs after one compound is processed."""

    cid: str # e.g.: ATP
    status: str # ok/skip/error
    reason: Optional[str] 
    extra: Optional[str]
    log_records: List[Tuple[int, str]] # log messages collected
    deviation_warnings: List[Tuple[str, str]] # structured diagnostics, including informational codes
    report_info: Dict[str, str] = dataclasses.field(default_factory=dict)


def _report_info_from_record(rec: Mapping[str, object], extra: Optional[str] = None) -> Dict[str, str]:
    info: Dict[str, str] = {}
    ph_map = rec.get("ph_map")
    if isinstance(ph_map, Mapping):
        info["states"] = str(len({
            state_id
            for state_id in ph_map.values()
            if state_id not in {None, "", "none"}
        }))
    if extra:
        info["extra"] = extra
    return info


def _expected_hydrogen_count(state: Mapping[str, object], comp: CCDCompound) -> int:
    """Return the number of hydrogen geometry entries expected for a state."""
    if state.get("protonation_source") == ProtonationSource.FIXED_CCD_DIRECT_GEOMETRY:
        return sum(is_hydrogen_symbol(atom.element) for atom in comp.atoms.values())

    smiles = state.get("smiles_canonical")
    if not isinstance(smiles, str) or not smiles:
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(atom.GetAtomicNum() == 1 for atom in Chem.AddHs(mol).GetAtoms())


def _count_incomplete_h_geometry_entries(
    rec: Mapping[str, object],
    comp: CCDCompound,
    omitted_h_counts: Optional[Mapping[str, int]] = None,
) -> Tuple[int, int]:
    """Count incomplete entries and unexpected omissions."""
    omitted_h_counts = omitted_h_counts or {}
    partial_count = 0
    missing_count = 0
    states = rec.get("states")
    state_entries = states if isinstance(states, list) else []
    for state in state_entries:
        if not isinstance(state, Mapping):
            continue
        all_h = state.get("all_h")
        h_entries = all_h if isinstance(all_h, list) else []
        emitted_count = 0
        for h_entry in h_entries:
            if not isinstance(h_entry, Mapping):
                partial_count += 1
                continue
            emitted_count += 1
            angle = h_entry.get("bond_angle_deg")
            dihedral = h_entry.get("dihedral_deg")
            dihedral_ref = h_entry.get("dihedral_ref_atom")
            # At the database's four-decimal angle precision, 0° and 180° need no dihedral.
            linear = (
                angle is not None
                and 0 <= angle <= 180
                and round(angle, 4) in (0, 180)
                and dihedral is None
                and dihedral_ref is None
            )
            if (
                h_entry.get("bonded_atom") is None
                or h_entry.get("bond_length") is None
                or h_entry.get("angle_ref_atom") is None
                or angle is None
                or (not linear and (dihedral is None or dihedral_ref is None))
            ):
                partial_count += 1
        omitted_count = omitted_h_counts.get(str(state.get("state_id")), 0)
        expected_count = _expected_hydrogen_count(state, comp) - omitted_count
        missing_count += max(expected_count - emitted_count, 0)
    return partial_count, missing_count


def _process_one_impl(task: Tuple) -> WorkerResult:
    """
    Process one CCD compound and write its JSON output file.
    """
    (
        cid, comp, in_skip, outdir, pH_grid, seed,
        visual_debug_enabled, visual_debug_dir,
    ) = task

    logger, handler = _make_worker_logger()
    out_path = os.path.join(outdir, f"{cid}.json")
    deviation_warnings: Dict[str, str] = {}
    route = classify_processing_route(comp)
    expected_path = route.engine_label
    visual_debug = VisualDebugSession(visual_debug_enabled, visual_debug_dir, cid, logger)

    if visual_debug_enabled:
        visual_debug.ccd_input(comp)
        visual_debug.note(
            "expected_processing_path",
            "Expected processing path selected before per-compound execution.",
            {"expected_path": expected_path},
        )

    def finish(
        status: str,
        reason: Optional[str],
        extra: Optional[str] = None,
        report_info: Optional[Dict[str, str]] = None,
    ) -> WorkerResult:
        info = {"route_kind": route.kind.value, "expected_path": expected_path}
        if report_info:
            info.update(report_info)
        if extra:
            info.setdefault("extra", extra)
        return WorkerResult(
            cid,
            status,
            reason,
            extra,
            handler.records,
            sorted(deviation_warnings.items(), key=lambda item: item[0]),
            info,
        )

    def warn_deviation(code: str, message: str) -> None:
        if code in deviation_warnings:
            return # prevent duplicates
        deviation_warnings[code] = message

    def internal_state_id_for_state(state: Mapping[str, object]) -> Optional[str]:
        smiles = state.get("smiles_canonical")
        if isinstance(smiles, str) and smiles:
            return state_id_from_smiles(smiles)

        source = str(state.get("protonation_source") or "")
        if source == ProtonationSource.FIXED_CCD_DIRECT_GEOMETRY:
            return state_id_from_text(f"fixed_ccd_geometry:{cid}")
        return None

    def debug_fixed_state_visuals(
        rec: Mapping[str, object],
        *,
        source_label: str,
    ) -> None:
        states = rec.get("states")
        state_entries = states if isinstance(states, list) else []
        for state in state_entries:
            if not isinstance(state, Mapping):
                continue
            internal_state_id = internal_state_id_for_state(state)
            final_state_id = state.get("state_id")
            if not internal_state_id or final_state_id is None:
                continue

            final_state_id_s = str(final_state_id)
            extra = {
                "final_json_state_id": final_state_id,
                "internal_state_id": internal_state_id,
                "protonation_source": state.get("protonation_source"),
                "source": source_label,
            }
            visual_debug.ccd_state(comp, final_state_id_s, extra=extra)

    def finish_from_record(
        rec: Mapping[str, object],
        status: str,
        reason: Optional[str],
        extra: Optional[str] = None,
        *,
        omitted_h_counts: Optional[Mapping[str, int]] = None,
    ) -> WorkerResult:
        partial_h_geometry_count, missing_h_geometry_count = (
            _count_incomplete_h_geometry_entries(rec, comp, omitted_h_counts)
        )
        if partial_h_geometry_count or missing_h_geometry_count:
            details = []
            if partial_h_geometry_count:
                details.append(
                    f"{partial_h_geometry_count} emitted hydrogen geometry "
                    f"entr{'y is' if partial_h_geometry_count == 1 else 'ies are'} incomplete"
                )
            if missing_h_geometry_count:
                details.append(
                    f"{missing_h_geometry_count} expected hydrogen geometry "
                    f"entr{'y is' if missing_h_geometry_count == 1 else 'ies are'} missing"
                )
            warn_deviation(
                DeviationCode.PARTIAL_H_GEOMETRY,
                "; ".join(details),
            )

        state_summaries = []
        states = rec.get("states")
        state_entries = states if isinstance(states, list) else []
        for state in state_entries:
            if not isinstance(state, Mapping):
                continue
            all_h = state.get("all_h")
            internal_state_id = internal_state_id_for_state(state)
            final_state_id = state.get("state_id")
            state_summaries.append({
                "state_id": final_state_id,
                "internal_state_id": internal_state_id,
                "smiles_canonical": state.get("smiles_canonical"),
                "formal_charge": state.get("formal_charge"),
                "protonation_source": state.get("protonation_source"),
                "num_all_h": len(all_h) if isinstance(all_h, list) else 0,
            })
            if internal_state_id and final_state_id is not None:
                visual_debug.json_note(
                    "final_state_id_mapping",
                    {
                        "internal_state_id": internal_state_id,
                        "final_json_state_id": final_state_id,
                        "smiles_canonical": state.get("smiles_canonical"),
                        "protonation_source": state.get("protonation_source"),
                    },
                    state_id=str(final_state_id),
                )

        metadata = rec.get("metadata")
        visual_debug.json_note(
            "final_output_record_summary",
            {
                "status": status,
                "reason": reason,
                "extra": extra,
                "metadata": metadata if isinstance(metadata, Mapping) else {},
                "state_count": len(state_summaries),
                "state_summaries": state_summaries,
                "ph_map": rec.get("ph_map", {}),
            },
        )
        return finish(
            status,
            reason,
            extra,
            _report_info_from_record(rec, extra),
        )

    def write_record_json(rec: Mapping[str, object]) -> None:
        with open(out_path, "w", encoding="utf-8") as out_file:
            json.dump(rec, out_file, indent=2, ensure_ascii=False)

    def write_and_finish_logged_record(
        rec: Mapping[str, object],
        status: str,
        reason: Optional[str],
        level: int,
    ) -> WorkerResult:
        write_record_json(rec)
        result = finish_from_record(rec, status, reason)
        states = result.report_info.get("states", "?")
        if status == "skip":
            logger.log(level, "%s skipped (states=%s): %s", cid, states, reason or "unknown")
        else:
            logger.log(level, "%s error (states=%s): %s", cid, states, reason or "error")
        return result

    def write_and_finish_metadata_record(
        rec: Mapping[str, object],
        *,
        ok_extra: Optional[str] = None,
        omitted_h_counts: Optional[Mapping[str, int]] = None,
    ) -> WorkerResult:
        metadata = rec.get("metadata")
        metadata_map = metadata if isinstance(metadata, Mapping) else {}
        processing_status = str(metadata_map.get("processing_status") or "error")
        write_record_json(rec)
        if processing_status == "ok":
            result = finish_from_record(
                rec, "ok", None, ok_extra, omitted_h_counts=omitted_h_counts
            )
            logger.info("%s ok (states=%s)", cid, result.report_info.get("states", "?"))
            return result

        msg = str(metadata_map.get("message") or "error")
        logger.error("%s %s: %s", cid, processing_status, msg)
        return finish_from_record(rec, "err", msg)

    if in_skip:
        visual_debug.note("skiplist", "Compound skipped before molecule construction.")
        rec = make_output_record(
            comp,
            "skipped",
            "skiplist",
            states=[],
            ph_map=make_none_ph_map(pH_grid),
        )
        return write_and_finish_logged_record(
            rec, "skip", "skiplist", logging.INFO
        )

    if route.is_fixed_ccd:
        if route.fixed_reason is None:
            raise RuntimeError("fixed CCD route missing fixed export metadata")
        rec = make_fixed_ccd_output_record(
            comp,
            pH_grid,
            route.engine_label,
            logger,
            visual_debug=visual_debug,
        )
        debug_fixed_state_visuals(
            rec,
            source_label=f"fixed_ccd_{route.fixed_reason.value}",
        )
        visual_debug.note(
            "fixed_ccd_output_record",
            "Output was generated directly from CCD data as a fixed state.",
            {
                "engine": route.engine_label,
                "reason": route.fixed_reason.value,
            },
        )

        return write_and_finish_metadata_record(
            rec,
            ok_extra=f"fixed_reason={route.fixed_reason.value}",
        )

    mol, err = build_rdkit_mol_from_ccd(comp)
    visual_debug.rdkit_from_ccd(
        comp, mol, extra={"path": "standard_rdkit_build", "error": err}
    )
    if mol is None:
        err_s = str(err or "")
        if err_s.startswith("sanitize_failed:"):
            warn_deviation(
                DeviationCode.SANITIZE_FAILED_FIXED_CCD_FALLBACK,
                "RDKit build sanitize failure; using fixed CCD direct-geometry fallback",
            )
            logger.debug("%s: sanitize fallback reason detail: %s", cid, err_s)
            rec = make_fixed_ccd_output_record(
                comp,
                pH_grid,
                route.engine_label,
                logger,
                recovery=ProcessingRecoveryKind.CCD_DIRECT_AFTER_SANITIZE_FAILURE,
                visual_debug=visual_debug,
            )
            debug_fixed_state_visuals(
                rec,
                source_label=DeviationCode.SANITIZE_FAILED_FIXED_CCD_FALLBACK,
            )
            visual_debug.note(
                DeviationCode.SANITIZE_FAILED_FIXED_CCD_FALLBACK,
                "RDKit sanitization failed; output was generated from fixed CCD direct geometry.",
                {"error": err_s},
            )
            return write_and_finish_metadata_record(
                rec,
            )

        rec = make_output_record(
            comp,
            "skipped",
            err,
            states=[],
            ph_map=make_none_ph_map(pH_grid),
        )
        return write_and_finish_logged_record(
            rec, "skip", str(err), logging.WARNING
        )

    try:
        processor = CompoundProcessor(
            comp,
            mol,
            pH_grid,
            seed,
            logger,
            deviation_warn=warn_deviation,
            visual_debug=visual_debug,
            route=route,
        )
        rec = processor.process()
        ph_map = rec.get("ph_map")
        unique_states = len(
            {
                state_id
                for state_id in (
                    ph_map.values() if isinstance(ph_map, Mapping) else ()
                )
                if state_id not in {None, "", "none"}
            }
        )
        return write_and_finish_metadata_record(
            rec,
            ok_extra=f"states={unique_states}",
            omitted_h_counts=processor.omitted_h_counts,
        )
    except Exception as exc:
        msg = f"exception:{type(exc).__name__}"
        visual_debug.note(
            "compound_processing_exception",
            "Compound processing raised an exception after initial checkpoints.",
            {"exception": msg},
        )
        rec = make_output_record(
            comp,
            "error",
            msg,
            states=[],
            ph_map=make_none_ph_map(pH_grid),
        )
        return write_and_finish_logged_record(
            rec, "err", msg, logging.ERROR
        )


def process_one(task: Tuple) -> WorkerResult:
    """Process one compound without allowing its failure to abort the batch."""
    try:
        return _process_one_impl(task)
    except Exception as exc:
        (
            cid, comp, _in_skip, outdir, pH_grid, _seed,
            _visual_debug_enabled, _visual_debug_dir,
        ) = task
        reason = f"exception:{type(exc).__name__}"
        log_records = [
            (logging.ERROR, f"{cid} error: {reason}"),
        ]
        detail = str(exc).strip()
        if detail:
            log_records.append((logging.DEBUG, f"{cid}: exception detail: {detail}"))

        try:
            rec = make_output_record(
                comp,
                "error",
                reason,
                states=[],
                ph_map=make_none_ph_map(pH_grid),
            )
            out_path = os.path.join(outdir, f"{cid}.json")
            with open(out_path, "w", encoding="utf-8") as out_file:
                json.dump(rec, out_file, indent=2, ensure_ascii=False)
        except Exception as write_exc:
            write_failure = f"error_record_write_failed:{type(write_exc).__name__}"
            reason = f"{reason};{write_failure}"
            log_records.append(
                (logging.ERROR, f"{cid}: {write_failure}")
            )

        return WorkerResult(
            cid=cid,
            status="err",
            reason=reason,
            extra=None,
            log_records=log_records,
            deviation_warnings=[],
        )
