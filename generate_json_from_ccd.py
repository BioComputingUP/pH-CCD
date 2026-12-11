from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import signal
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from itertools import islice
from typing import DefaultDict, Dict, Iterable, Iterator, List, Optional, Tuple

# Apply before importing native libraries. Spawned workers inherit these limits.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]

# Project modules
from ccd_ph_dict.ccd_parser import parse_ccd_cif
from ccd_ph_dict.constants import (
    DEFAULT_ETKDG_SEED,
    INFORMATIONAL_DEVIATION_CODES,
    PH_MAX_FIXED,
    PH_MIN_FIXED,
    DeviationCode,
)
from ccd_ph_dict.protonation import validate_pkasso_backend
from ccd_ph_dict.pymol_geometry import _PYMOL_AVAILABLE
from ccd_ph_dict.routing import classify_processing_route, route_family_for_report
from ccd_ph_dict.utils import (
    env_flag_enabled,
    load_skiplist,
    normalize_requested_ccd_id,
)
from ccd_ph_dict.worker import WorkerResult, configure_rdkit_logging, process_one


_PH_TENTH = Decimal("0.1") # Constant representing one decimal place
_PH_MIN_DEC = Decimal(str(PH_MIN_FIXED))
_PH_MAX_DEC = Decimal(str(PH_MAX_FIXED))
_RUN_LOG_PREFIX = "ccd_ph_dict_run"

_FALLBACK_LABELS = {
    DeviationCode.CCD_FALLBACK_NO_PROTONATION_STATES: "Direct CCD->PyMOL fallback after no usable protonation states with geometry",
    DeviationCode.NUCLEOBASE_OVERLAY_FALLBACK_TO_PKASSO: "Nucleobase overlay fallback to pKasso",
    DeviationCode.OPENBABEL_HBOND_RDKIT_FALLBACK: "OpenBabel H-bond fallback to RDKit",
    DeviationCode.RDKIT_ETKDG_GEOMETRY_FALLBACK: "Reusable RDKit ETKDG geometry template",
    DeviationCode.SANITIZE_FAILED_FIXED_CCD_FALLBACK: "Sanitize failure fallback to fixed CCD",
}

_WARNING_LABELS = {
    DeviationCode.CCD_STEREO_UNRESOLVED: "unresolved CCD stereochemistry",
    DeviationCode.PKASSO_PREDICTION_FAILED: "pKasso prediction failed",
    DeviationCode.PKASSO_PREDICTION_WARNING: "pKasso prediction warning",
    DeviationCode.PKASSO_SCAN_TIMEOUT: "pKasso scan timed out",
    DeviationCode.PKASSO_RECONSTRUCTION_FAILED: "pKasso state reconstruction failed",
    DeviationCode.PKASSO_ATOM_MAPPING_SEARCH_LIMIT: "CCD atom mapping search limit reached",
    DeviationCode.PARTIAL_H_GEOMETRY: "partial hydrogen geometry fields",
    DeviationCode.PH_GAP_STATE_PROPAGATION: "pH gaps filled by nearest-neighbor propagation",
    DeviationCode.RDKIT_ETKDG_TEMPLATE_FAILED: "failed RDKit ETKDG geometry-template generation",
}


class TqdmLoggingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if tqdm is not None:
                tqdm.write(msg)
            else:
                print(msg)
        except Exception:
            self.handleError(record)


def setup_logger(verbose: bool, log_path: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger("ccd_ph_protonation")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for old in list(logger.handlers):
        logger.removeHandler(old)
        try:
            old.close()
        except Exception:
            pass

    level = logging.DEBUG if verbose else logging.INFO
    stream_handler: logging.Handler = (
        TqdmLoggingHandler() if tqdm is not None else logging.StreamHandler(sys.stdout)
    )
    stream_handler.setLevel(level)
    stream_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(stream_handler)

    if verbose and log_path:
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(file_handler)
    return logger


def _normalize_ph_step(raw_step: float) -> Tuple[float, bool]:
    """To sanitize the pH step when given by user. pH must be positive and have one decimal digit."""
    try:
        raw_dec = Decimal(str(raw_step))
    except InvalidOperation as exc:
        raise ValueError("--ph-step must be a finite number") from exc

    if not raw_dec.is_finite():
        raise ValueError("--ph-step must be a finite number")
    if raw_dec <= 0:
        raise ValueError("--ph-step must be > 0")

    normalized = raw_dec.quantize(_PH_TENTH, rounding=ROUND_CEILING) # Rounds the pH step upward to one decimal place
    if normalized > _PH_MAX_DEC:
        raise ValueError(
            f"--ph-step rounds up to {normalized:.1f}; the effective one-decimal "
            f"step must be between {_PH_TENTH:.1f} and {_PH_MAX_DEC:.1f}"
        )
    return float(normalized), normalized != raw_dec # Returns the pH step + a bool indicating whether it was changed


def _build_ph_grid(step: float) -> List[float]:
    """Builds the actual list of pH values that will be checked: the pH grid.
    0.0, 0.5, 1.0, 1.5, ..., 14.0 (for 0.5 step)"""
    step_tenths = int(round(step * 10))
    min_tenths = int(round(PH_MIN_FIXED * 10))
    max_tenths = int(round(PH_MAX_FIXED * 10))
    return [tenths / 10.0 for tenths in range(min_tenths, max_tenths + 1, step_tenths)]


def _format_compound_list(compound_ids: Iterable[str]) -> str:
    ids = sorted(compound_ids)
    return ", ".join(ids) if ids else "none" # Format for report


def _log_compound_summary_report(
    logger: logging.Logger,
    fully_ok_main: List[str],
    fully_ok_biopolymer: List[str],
    fully_ok_ccd_direct: List[str],
    ok_with_fallbacks: List[str],
    ok_with_warnings_only: List[str],
    fallback_by_code: Dict[str, List[str]],
    warning_by_code: Dict[str, List[str]],
    skipped: List[str],
    errors: List[str],
) -> None:
    fully_ok_total = (
        len(fully_ok_main) + len(fully_ok_biopolymer) + len(fully_ok_ccd_direct)
    )
    fallback_total = len(set().union(*fallback_by_code.values())) if fallback_by_code else 0
    warning_total = len(set().union(*warning_by_code.values())) if warning_by_code else 0
    outcome_total = (
        fully_ok_total
        + len(ok_with_fallbacks)
        + len(ok_with_warnings_only)
        + len(skipped)
        + len(errors)
    )

    logger.info("")
    logger.info("Detailed summary report:")
    logger.info("Outcome summary (mutually exclusive; total=%d):", outcome_total)
    logger.info("- Cleanly OK (%d)", fully_ok_total)
    logger.info("- OK with fallbacks (%d)", len(ok_with_fallbacks))
    logger.info("- OK with warnings only (%d)", len(ok_with_warnings_only))
    logger.info("- Skipped (%d)", len(skipped))
    logger.info("- Errors (%d)", len(errors))

    logger.info("Cleanly OK compounds (%d):", fully_ok_total)
    logger.info(
        "- Compounds that completed the main workflow (%d): %s",
        len(fully_ok_main),
        _format_compound_list(fully_ok_main),
    )
    logger.info(
        "- Compounds that went through amino acid/nucleotide/amino acid-like/nucleotide-like paths (%d): %s",
        len(fully_ok_biopolymer),
        _format_compound_list(fully_ok_biopolymer),
    )
    logger.info(
        "- Compounds that went through CCD->PyMOL path (%d): %s",
        len(fully_ok_ccd_direct),
        _format_compound_list(fully_ok_ccd_direct),
    )

    logger.info("Diagnostic annotations (non-exclusive):")
    logger.info("Fallbacks used (%d compounds):", fallback_total)
    if fallback_by_code:
        for code in sorted(fallback_by_code, key=lambda item: _FALLBACK_LABELS.get(item, item)):
            ids = fallback_by_code[code]
            logger.info(
                "- %s (%d): %s",
                _FALLBACK_LABELS.get(code, code),
                len(ids),
                _format_compound_list(ids),
            )
    else:
        logger.info("- none (0): none")

    logger.info("Warnings (%d compounds):", warning_total)
    if warning_by_code:
        pkasso_failed_ids = set(warning_by_code.get(DeviationCode.PKASSO_PREDICTION_FAILED, ()))
        for code in sorted(warning_by_code, key=lambda item: _WARNING_LABELS.get(item, item)):
            ids = warning_by_code[code]
            if code == DeviationCode.PKASSO_PREDICTION_WARNING:
                ids = [cid for cid in ids if cid not in pkasso_failed_ids]
                if not ids:
                    continue
            logger.info(
                "- Compounds with %s (%d): %s",
                _WARNING_LABELS.get(code, code),
                len(ids),
                _format_compound_list(ids),
            )
    else:
        logger.info("- none (0): none")

    logger.info("Skipped compounds (%d): %s", len(skipped), _format_compound_list(skipped))
    logger.info("Compounds with errors (%d): %s", len(errors), _format_compound_list(errors))


def _check_pkasso_backend(
    logger: logging.Logger, executor: Optional[ProcessPoolExecutor] = None
) -> None:
    try:
        if executor is None:
            validate_pkasso_backend()
        else:
            executor.submit(validate_pkasso_backend).result()
    except Exception as exc:
        logger.error("pKasso startup check failed (%s): %s", type(exc).__name__, exc)
        sys.exit(2)


def _initialize_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure_rdkit_logging()


def _process_parallel(
    tasks: Iterable[Tuple], jobs: int, executor: ProcessPoolExecutor
) -> Iterator[WorkerResult]:
    task_iter = iter(tasks)
    # Keep workers supplied without creating a future for every CCD compound.
    pending = {executor.submit(process_one, task) for task in islice(task_iter, 2 * jobs)}
    while pending:
        completed, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in completed:
            yield future.result()
            task = next(task_iter, None)
            if task is not None:
                pending.add(executor.submit(process_one, task))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate pH-aware hydrogen dictionaries for CCD",
        allow_abbrev=False,
    )
    ap.add_argument("--ccd", required=True, help="Path to CCD CIF file")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--ids", nargs="*", help="CCD IDs to process (default: all)")
    ap.add_argument("--skiplist", default=None, help="File with CCD IDs to skip")
    ap.add_argument(
        "--ph-step",
        type=float,
        default=0.5,
        help=(
            "pH grid step size. Rounded up to one decimal place to "
            f"match the fixed {PH_MIN_FIXED:.1f}-{PH_MAX_FIXED:.1f} grid representation"
        ),
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="Show detailed worker diagnostics")
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel worker processes (default: 1 = serial)",
    )
    ap.add_argument(
        "--visual-debug",
        action="store_true",
        help=(
            "Write visual per-compound checkpoints under <outdir>/visual_debug "
            "(also enabled by VISUAL_DEBUG=1)"
        ),
    )
    args = ap.parse_args()

    requested_ph_step = args.ph_step
    try:
        args.ph_step, ph_step_changed = _normalize_ph_step(args.ph_step)
    except ValueError as exc:
        ap.error(str(exc))
    if args.jobs < 1:
        ap.error("--jobs must be >= 1")

    run_log_path = None
    if args.verbose:
        reports_dir = "reports"
        os.makedirs(reports_dir, exist_ok=True)
        run_log_path = os.path.join(
            reports_dir,
            f"{_RUN_LOG_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        )
    logger = setup_logger(args.verbose, run_log_path)
    if args.verbose:
        logger.info("Run log file: %s", run_log_path)
    if ph_step_changed:
        logger.warning(
            "Requested --ph-step %s was rounded up to one decimal place; using %.1f",
            requested_ph_step,
            args.ph_step,
        )
    if args.verbose:
        logger.info(
            "Fixed settings: seed=%d",
            DEFAULT_ETKDG_SEED,
        )

    os.makedirs(args.outdir, exist_ok=True)
    visual_debug_enabled = bool(args.visual_debug or env_flag_enabled("VISUAL_DEBUG"))
    visual_debug_dir = os.path.join(args.outdir, "visual_debug")
    if visual_debug_enabled:
        os.makedirs(visual_debug_dir, exist_ok=True)
        if args.verbose:
            logger.info("Visual debug checkpoints: %s", visual_debug_dir)
    wanted = (
        {normalize_requested_ccd_id(x) for x in (args.ids or []) if normalize_requested_ccd_id(x)}
        or None
    )
    skip = load_skiplist(args.skiplist)
    pH_grid = _build_ph_grid(args.ph_step)
    if args.verbose:
        logger.info(
            "Using one-decimal pH grid step %.1f; generated %d pH points from %.1f to %.1f",
            args.ph_step,
            len(pH_grid),
            pH_grid[0],
            pH_grid[-1],
        )

    if args.verbose:
        compounds = parse_ccd_cif(args.ccd, logger)
    else:
        handler_levels = [handler.level for handler in logger.handlers]
        for handler in logger.handlers:
            handler.setLevel(logging.ERROR)
        try:
            compounds = parse_ccd_cif(args.ccd, logger)
        finally:
            for handler, level in zip(logger.handlers, handler_levels):
                handler.setLevel(level)
    unmatched: List[str] = []
    if wanted is not None:
        unmatched = sorted(wanted - set(compounds.keys())) # Ids requested that are not present
        if args.verbose:
            logger.info("Requested IDs: %d", len(wanted))
        if unmatched:
            logger.warning(
                "Requested IDs not found in CCD (%d): %s",
                len(unmatched),
                ", ".join(unmatched),
            )

    selected_items = [
        (cid, comp) for cid, comp in compounds.items()
        if wanted is None or cid in wanted
    ]
    total = len(selected_items)
    if args.verbose:
        logger.info("Compounds to process: %d", total)
    if tqdm is None and args.verbose:
        logger.warning("tqdm not installed; progress bar disabled")

    need_pkasso = any(
        cid not in skip and classify_processing_route(comp).requires_pkasso
        for cid, comp in selected_items
    )
    # Start clean interpreters when running native inference or PyMOL in workers.
    worker_context = multiprocessing.get_context("spawn" if need_pkasso or _PYMOL_AVAILABLE else None)
    if args.jobs > 1 and args.verbose:
        logger.info(
            "Parallel mode: %d workers (start_method=%s)",
            args.jobs,
            worker_context.get_start_method(),
        )

    tasks = [
        (
            cid, comp, cid in skip, args.outdir, pH_grid,
            DEFAULT_ETKDG_SEED,
            visual_debug_enabled, visual_debug_dir,
        )
        for cid, comp in selected_items
    ]

    n_ok = n_skip = n_err = 0
    reasons: Dict[str, int] = {}
    fully_ok_main: List[str] = []
    fully_ok_biopolymer: List[str] = []
    fully_ok_ccd_direct: List[str] = []
    ok_with_fallbacks: List[str] = []
    ok_with_warnings_only: List[str] = []
    fallback_by_code: DefaultDict[str, List[str]] = defaultdict(list)
    warning_by_code: DefaultDict[str, List[str]] = defaultdict(list)
    skipped: List[str] = []
    errors: List[str] = []

    def collect_result(res: WorkerResult) -> None:
        nonlocal n_ok, n_skip, n_err
        if args.verbose:
            for levelno, msg in res.log_records:
                logger.log(levelno, "%s", msg)
        for code, msg in res.deviation_warnings:
            level = logging.INFO if code in INFORMATIONAL_DEVIATION_CODES else logging.WARNING
            logger.log(level, "%s deviation [%s]: %s", res.cid, code, msg)

        deviation_codes = {code for code, _msg in res.deviation_warnings}
        fallback_codes = deviation_codes & set(_FALLBACK_LABELS)
        warning_codes = deviation_codes - fallback_codes - INFORMATIONAL_DEVIATION_CODES
        states = res.report_info.get("states")
        if states is None and res.extra and res.extra.startswith("states="):
            states = res.extra.split("=", 1)[1]

        if res.status == "ok":
            n_ok += 1
            for code in fallback_codes:
                fallback_by_code[code].append(res.cid)
            for code in warning_codes:
                warning_by_code[code].append(res.cid)
            if fallback_codes:
                ok_with_fallbacks.append(res.cid)
            elif warning_codes:
                ok_with_warnings_only.append(res.cid)
            else:
                family = route_family_for_report(res.report_info.get("route_kind", ""))
                if family == "general_path":
                    fully_ok_main.append(res.cid)
                elif family in {"standard_biopolymer_path", "biopolymer_like_path"}:
                    fully_ok_biopolymer.append(res.cid)
                elif family == "ccd_direct_fixed_path":
                    fully_ok_ccd_direct.append(res.cid)
            if not args.verbose:
                logger.info("%s ok (states=%s)", res.cid, states or "?")
        elif res.status == "skip":
            n_skip += 1
            skipped.append(res.cid)
            reason = res.reason or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
            if not args.verbose:
                logger.info("%s skipped (states=%s): %s", res.cid, states or "?", reason)
        else:
            n_err += 1
            errors.append(res.cid)
            reason = res.reason or "error"
            reasons[reason] = reasons.get(reason, 0) + 1
            if not args.verbose:
                logger.error("%s error (states=%s): %s", res.cid, states or "?", reason)

    if args.jobs == 1:
        configure_rdkit_logging()
        if need_pkasso:
            _check_pkasso_backend(logger)
        iterator: object = tasks
        if tqdm is not None and total > 0:
            iterator = tqdm(tasks, total=total, desc="CCD", unit="cmp",
                            dynamic_ncols=True, smoothing=0.1)
        for task in iterator:
            collect_result(process_one(task))
            if tqdm is not None and total > 0:
                iterator.set_postfix(ok=n_ok, skip=n_skip, err=n_err, refresh=False)  # type: ignore[union-attr]
    else:
        try:
            with ProcessPoolExecutor(
                max_workers=args.jobs,
                mp_context=worker_context,
                initializer=_initialize_worker,
            ) as executor:
                try:
                    if need_pkasso:
                        _check_pkasso_backend(logger, executor)
                    results_iter = _process_parallel(tasks, args.jobs, executor)
                    if tqdm is not None and total > 0:
                        results_iter = tqdm(results_iter, total=total, desc="CCD", unit="cmp",
                                            dynamic_ncols=True, smoothing=0.1)
                    for res in results_iter:
                        collect_result(res)
                        if tqdm is not None and total > 0:
                            results_iter.set_postfix(ok=n_ok, skip=n_skip, err=n_err, refresh=False)  # type: ignore[union-attr]
                except KeyboardInterrupt:
                    # Python 3.12 has no public API to kill executor workers.
                    for worker in list(executor._processes.values()):
                        worker.kill()
                    logger.warning(
                        "Generation interrupted (%d/%d results received). Do not convert this output directory.",
                        n_ok + n_skip + n_err,
                        total,
                    )
                    raise SystemExit(130) from None
        except BrokenProcessPool as exc:
            logger.error(
                "A worker process exited abruptly. Generation is incomplete (%d/%d results received). "
                "Do not convert this output directory. %s",
                n_ok + n_skip + n_err,
                total,
                exc,
            )
            sys.exit(1)

    logger.info("Summary: ok=%d  skipped=%d  error=%d", n_ok, n_skip, n_err)
    if reasons:
        logger.info("Top reasons:")
        for key, value in sorted(reasons.items(), key=lambda item: (-item[1], item[0])):
            logger.info("  %-40s : %d", key, value)
    _log_compound_summary_report(
        logger,
        fully_ok_main,
        fully_ok_biopolymer,
        fully_ok_ccd_direct,
        ok_with_fallbacks,
        ok_with_warnings_only,
        dict(fallback_by_code),
        dict(warning_by_code),
        skipped,
        errors,
    )

    if n_err > 0 or unmatched:
        sys.exit(1)


if __name__ == "__main__":
    main()
