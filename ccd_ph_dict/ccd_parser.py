"""
CCD CIF parser.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import gemmi

from .models import CCDAtom, CCDBond, CCDCompound
from .utils import normalize_ccd_atom_name, strip_wrapping_quotes


# LOW-LEVEL CIF HELPERS

def _as_str(x) -> str:
    """Convert a CIF value to a plain string, stripping whitespace."""
    return str(x).strip() if x is not None else ""


def _col(table: gemmi.cif.Table, name: str) -> List[str]:
    """Extract a named CIF table column as stripped strings."""
    try:
        col = table.find_column(name)
    except RuntimeError:
        return []
    return [_as_str(v) for v in col] if col else []


def _to_float_or_none(x: str) -> Optional[float]:
    """Parse a CIF numeric field; returns ``None`` for missing/unknown values."""
    t = (x or "").strip()
    if t in {"", "?", "."}:
        return None
    try:
        return float(t)
    except Exception:
        return None


def _row_xyz(
    xs: List[str], ys: List[str], zs: List[str], idx: int
) -> Optional[Tuple[float, float, float]]:
    """Unpack one (x, y, z) triple from three parallel CIF string columns."""
    if idx >= len(xs) or idx >= len(ys) or idx >= len(zs):
        return None
    x = _to_float_or_none(xs[idx])
    y = _to_float_or_none(ys[idx])
    z = _to_float_or_none(zs[idx])
    if x is None or y is None or z is None:
        return None
    return (float(x), float(y), float(z))


# MAIN PARSER

def parse_ccd_cif(ccd_path: str, logger: logging.Logger) -> Dict[str, CCDCompound]:
    """
    Parse a CCD CIF file and return all successfully parsed compounds.

    Compounds with missing or invalid atom tables are logged and dropped.
    OBS (obsolete) entries are not dropped solely because they are OBS; the
    flag is only included in drop warnings when an OBS entry also fails the
    structural checks. Missing or malformed bond data is tolerated: malformed
    bond rows are ignored, and entries with no usable bond rows are still kept.

    Parameters:
        ccd_path:
            Path to the CCD-format CIF file (e.g. "components.cif").
        logger:
            Logger instance for warnings and progress messages.

    Returns:
        Dict[str, CCDCompound]
            Upper-case CCD identifier → compound data.
    """
    doc = gemmi.cif.read_file(ccd_path)
    compounds: Dict[str, CCDCompound] = {}

    for block in doc:
        ccd_id = block.name.strip()
        if not ccd_id or ccd_id.startswith("_"):
            continue
        ccd_up = ccd_id.upper()

        release_status = strip_wrapping_quotes(
            _as_str(block.find_value("_chem_comp.pdbx_release_status"))
        ).upper()
        is_obs = release_status == "OBS"

        def drop_warning(reason: str) -> None:
            if is_obs:
                logger.warning("%s dropped: %s (flagged OBS)", ccd_up, reason)
            else:
                logger.warning("%s dropped: %s", ccd_up, reason)

        atom_table = block.find_mmcif_category("_chem_comp_atom.")
        bond_table = block.find_mmcif_category("_chem_comp_bond.")
        if not atom_table:
            drop_warning("missing _chem_comp_atom category")
            continue

        # Atoms 
        atom_ids = [normalize_ccd_atom_name(x) for x in _col(atom_table, "atom_id")]
        elements = _col(atom_table, "type_symbol")
        charges = _col(atom_table, "charge")
        atom_stereo = _col(atom_table, "pdbx_stereo_config")
        model_xs = _col(atom_table, "model_Cartn_x")
        model_ys = _col(atom_table, "model_Cartn_y")
        model_zs = _col(atom_table, "model_Cartn_z")
        ideal_xs = _col(atom_table, "pdbx_model_Cartn_x_ideal")
        ideal_ys = _col(atom_table, "pdbx_model_Cartn_y_ideal")
        ideal_zs = _col(atom_table, "pdbx_model_Cartn_z_ideal")

        if not atom_ids or not elements or len(atom_ids) != len(elements):
            drop_warning(
                f"invalid atom table (atom_ids={len(atom_ids)}, elements={len(elements)})"
            )
            continue

        if len(set(atom_ids)) != len(atom_ids):
            drop_warning("duplicate atom identifiers after normalization")
            continue

        atoms: Dict[str, CCDAtom] = {}
        for i, (atom_id, elem) in enumerate(zip(atom_ids, elements)):
            raw_charge = strip_wrapping_quotes(charges[i]) if i < len(charges) else ""
            try:
                charge = int(raw_charge)
            except ValueError:
                charge = None
            atoms[atom_id] = CCDAtom(
                atom_id=atom_id,
                element=elem.upper(),
                charge=charge,
                model_xyz=_row_xyz(model_xs, model_ys, model_zs, i),
                ideal_xyz=_row_xyz(ideal_xs, ideal_ys, ideal_zs, i),
                stereo_config=strip_wrapping_quotes(atom_stereo[i]).upper() if i < len(atom_stereo) else None,
            )

        # Bonds
        bonds: List[CCDBond] = []
        empty_bond_reason: Optional[str] = None
        if bond_table:
            a1s = [normalize_ccd_atom_name(x) for x in _col(bond_table, "atom_id_1")]
            a2s = [normalize_ccd_atom_name(x) for x in _col(bond_table, "atom_id_2")]
            orders = _col(bond_table, "value_order")
            aromatic_flags = _col(bond_table, "pdbx_aromatic_flag")
            stereo_configs = _col(bond_table, "pdbx_stereo_config")

            if a1s and a2s:
                n = min(len(a1s), len(a2s))
                if not orders:
                    orders = ["SING"] * n
                orders = (orders + ["SING"] * n)[:n]
                aromatic_flags = (aromatic_flags + [""] * n)[:n]
                stereo_configs = (stereo_configs + [""] * n)[:n]
                malformed_bond_rows = 0

                for a1, a2, order, aromatic, stereo in zip(
                    a1s[:n], a2s[:n], orders, aromatic_flags, stereo_configs
                ):
                    if not a1 or not a2:
                        malformed_bond_rows += 1
                        continue
                    if a1 not in atoms or a2 not in atoms:
                        malformed_bond_rows += 1
                        continue
                    arom_tok = (aromatic or "").strip().upper()
                    arom_flag = (
                        True if arom_tok == "Y" else (False if arom_tok == "N" else None)
                    )
                    bonds.append(CCDBond(
                        atom_id_1=a1, atom_id_2=a2,
                        order=order.upper(), aromatic_flag=arom_flag,
                        stereo_config=strip_wrapping_quotes(stereo).upper() or None,
                    ))
                if malformed_bond_rows:
                    logger.warning(
                        "%s: ignored %d malformed bond row(s) with missing or unknown atom references",
                        ccd_up, malformed_bond_rows,
                    )
                if not bonds:
                    empty_bond_reason = "empty bonds"
            elif not a1s or not a2s:
                empty_bond_reason = "empty bond rows"

        elif not bonds:
            empty_bond_reason = "no bond category"

        if empty_bond_reason:
            logger.debug("%s: including component with %s", ccd_up, empty_bond_reason)

        canonical_smiles = tuple(dict.fromkeys(
            strip_wrapping_quotes(row[1])
            for row in block.find("_pdbx_chem_comp_descriptor.", ["type", "descriptor"])
            if strip_wrapping_quotes(row[0]) == "SMILES_CANONICAL"
        ))
        compounds[ccd_up] = CCDCompound(
            ccd_id=ccd_up, atoms=atoms, bonds=bonds, canonical_smiles=canonical_smiles,
        )

    logger.info("CCD blocks parsed: %d", len(compounds))
    return compounds
