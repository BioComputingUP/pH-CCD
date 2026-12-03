"""
Visual debug checkpoint exports.
Used exclusively for debugging.
"""

from __future__ import annotations

import json
import os
import re
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple
import gemmi
from rdkit import Chem
from rdkit.Geometry import Point3D
from .models import CCDCompound
from .utils import (
    normalize_ccd_atom_name,
    normalize_element_symbol,
    rdkit_atom_name_for_export,
    selected_ccd_coordinate_attr,
)


def _safe_token(value: object, max_len: int = 80) -> str:
    text = str(value or "unknown").strip()
    text = text.replace("'", "prime")
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text)
    text = text.strip("._")
    return (text or "unknown")[:max_len]


def _ph_token(pH: Optional[float]) -> str:
    if pH is None:
        return ""
    return f"pH_{float(pH):04.1f}".replace(".", "_")


def _coerce_ph(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value) # type: ignore
    except (TypeError, ValueError):
        return None


def _state_id_from_label(label: str) -> Optional[str]:
    match = re.search(r"(state_[0-9a-fA-F]{20})", label or "")
    return match.group(1).lower() if match else None


def _atom_name(atom: Chem.Atom, serial: int, overrides: Optional[Dict[int, str]]) -> str:
    return rdkit_atom_name_for_export(atom, serial, overrides)


def _cif_text(value: object) -> str:
    """Return a CIF-safe scalar string for custom debug metadata."""
    return gemmi.cif.quote(str(value))


def _bond_loop(block: gemmi.cif.Block):
    return block.init_loop(
        "_chem_comp_bond.",
        ["comp_id", "atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"],
    )


def _rdkit_bond_order(bond: Chem.Bond) -> str:
    if bond.GetIsAromatic():
        return "AROM"
    return {
        1.0: "SING",
        2.0: "DOUB",
        3.0: "TRIP",
        4.0: "QUAD",
    }.get(float(bond.GetBondTypeAsDouble()), "SING")


def write_ccd_comp_to_mmcif(comp: CCDCompound, out_path: str) -> str:
    """Write CCD parser coordinates to an mmCIF file."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    coord_attr = selected_ccd_coordinate_attr(comp)

    doc = gemmi.cif.Document()
    block = doc.add_new_block(comp.ccd_id)
    block.set_pair("_entry.id", comp.ccd_id)
    block.set_pair("_software.name", "visual_debug_ccd_parser")
    block.set_pair("_ring_visual_debug.coord_frame", coord_attr)

    atom_site = block.init_loop(
        "_atom_site.",
        [
            "group_PDB", "id", "type_symbol", "label_atom_id",
            "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code",
            "Cartn_x", "Cartn_y", "Cartn_z",
            "occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num",
        ],
    )

    exported_atoms = set()
    serial = 1
    for atom_id, atom in comp.atoms.items():
        elem = normalize_element_symbol(atom.element)
        if not elem or elem == "*":
            continue
        coord = getattr(atom, coord_attr)
        if coord is None:
            continue
        atom_site.add_row([
            "ATOM", str(serial), elem, normalize_ccd_atom_name(atom_id),
            ".", comp.ccd_id, "A", "1", "1", "?",
            f"{float(coord[0]):.4f}", f"{float(coord[1]):.4f}", f"{float(coord[2]):.4f}",
            "1.00", "0.00", "1",
        ])
        exported_atoms.add(normalize_ccd_atom_name(atom_id))
        serial += 1

    bond_loop = _bond_loop(block)
    for bond in comp.bonds:
        atom_1 = normalize_ccd_atom_name(bond.atom_id_1)
        atom_2 = normalize_ccd_atom_name(bond.atom_id_2)
        if atom_1 not in exported_atoms or atom_2 not in exported_atoms:
            continue
        bond_loop.add_row([
            comp.ccd_id,
            atom_1,
            atom_2,
            bond.order,
            "Y" if bond.aromatic_flag is True else "N" if bond.aromatic_flag is False else "?",
        ])

    doc.write_file(out_path)
    return out_path


def mol_with_ccd_coordinates(comp: CCDCompound, mol: Chem.Mol) -> Tuple[Chem.Mol, List[str]]:
    """
    Return a copy of *mol* with one conformer populated from CCD coordinates.

    Atoms are matched through their ``ccd_name`` property.  Missing coordinates
    are placed at the origin and reported in the returned warning list.
    """
    coord_attr = selected_ccd_coordinate_attr(comp)
    out = Chem.Mol(mol)
    conf = Chem.Conformer(out.GetNumAtoms())
    warnings: List[str] = []

    for atom in out.GetAtoms():
        atom_idx = atom.GetIdx()
        if not atom.HasProp("ccd_name"):
            warnings.append(f"atom_index_{atom_idx}:missing_ccd_name")
            conf.SetAtomPosition(atom_idx, Point3D(0.0, 0.0, 0.0))
            continue
        atom_name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))
        ccd_atom = comp.atoms.get(atom_name)
        coord = getattr(ccd_atom, coord_attr) if ccd_atom is not None else None
        if coord is None:
            warnings.append(f"{atom_name}:missing_{coord_attr}")
            conf.SetAtomPosition(atom_idx, Point3D(0.0, 0.0, 0.0))
            continue
        conf.SetAtomPosition(atom_idx, Point3D(float(coord[0]), float(coord[1]), float(coord[2])))

    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    return out, warnings


def write_rdkit_mol_to_mmcif(
    mol: Chem.Mol,
    compound_id: str,
    out_path: str,
    checkpoint: str,
    metadata: Optional[Mapping[str, object]] = None,
    name_overrides: Optional[Dict[int, str]] = None,
    unplaced_atom_indices: Collection[int] = (),
) -> str:
    """Write an RDKit conformer to mmCIF with normalized atom names."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    conf = mol.GetConformer(0)
    metadata = metadata or {}

    doc = gemmi.cif.Document()
    block_name = _safe_token(f"{compound_id}_{checkpoint}", max_len=90)
    block = doc.add_new_block(block_name)
    block.set_pair("_entry.id", block_name)
    block.set_pair("_software.name", "visual_debug_rdkit")

    dbg = block.init_loop("_ring_visual_debug.", ["key", "value"])
    dbg.add_row(["checkpoint", _cif_text(checkpoint)])
    for key, value in sorted(metadata.items()):
        dbg.add_row([str(key), _cif_text(value)])

    atom_site = block.init_loop(
        "_atom_site.",
        [
            "group_PDB", "id", "type_symbol", "label_atom_id",
            "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code",
            "Cartn_x", "Cartn_y", "Cartn_z",
            "occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num",
        ],
    )

    atom_names = {}
    for serial, atom in enumerate(mol.GetAtoms(), start=1):
        idx = atom.GetIdx()
        xyz = ("?", "?", "?") if idx in unplaced_atom_indices else tuple(
            f"{value:.4f}" for value in conf.GetAtomPosition(idx)
        )
        atom_name = _atom_name(atom, serial, name_overrides)
        atom_names[idx] = atom_name
        atom_site.add_row([
            "ATOM", str(serial), atom.GetSymbol(),
            atom_name,
            ".", compound_id, "A", "1", "1", "?",
            *xyz,
            "1.00", "0.00", "1",
        ])

    bond_loop = _bond_loop(block)
    for bond in mol.GetBonds():
        bond_loop.add_row([
            compound_id,
            atom_names[bond.GetBeginAtomIdx()],
            atom_names[bond.GetEndAtomIdx()],
            _rdkit_bond_order(bond),
            "Y" if bond.GetIsAromatic() else "N",
        ])

    doc.write_file(out_path)
    return out_path


class VisualDebugSession:
    """Per-compound visual debug export session."""

    def __init__(
        self,
        enabled: bool,
        root_dir: str,
        compound_id: str,
        logger=None,
    ) -> None:
        self.enabled = bool(enabled)
        self.compound_id = compound_id
        self.logger = logger
        self._counter = 0
        self._seen_labels = set()
        self.compound_dir = os.path.join(root_dir, _safe_token(compound_id))
        if self.enabled:
            try:
                os.makedirs(self.compound_dir, exist_ok=True)
            except Exception as exc:
                self.enabled = False
                self._log_failure("session initialization", exc)
                return
            self.note("visual_debug_enabled", "Visual debug checkpoints enabled.")

    @classmethod
    def disabled(cls) -> "VisualDebugSession":
        return cls(False, "", "")

    def _next_prefix(self, label: str, pH: Optional[float] = None) -> str:
        self._counter += 1
        parts = [f"{self._counter:03d}", _safe_token(self.compound_id)]
        ph = _ph_token(pH)
        if ph:
            parts.append(ph)
        parts.append(_safe_token(label))
        return "_".join(parts)

    def _path(
        self,
        label: str,
        ext: str,
        pH: Optional[float] = None,
        state_id: Optional[str] = None,
    ) -> str:
        target_dir = self.compound_dir
        resolved_state_id = state_id or _state_id_from_label(label)
        if resolved_state_id:
            target_dir = os.path.join(
                self.compound_dir, "States", _safe_token(resolved_state_id)
            )
        os.makedirs(target_dir, exist_ok=True)
        return os.path.join(target_dir, f"{self._next_prefix(label, pH)}.{ext}")

    def _manifest(self, kind: str, label: str, paths: Sequence[str], extra: Optional[Mapping[str, object]] = None) -> None:
        if not self.enabled:
            return
        try:
            row = {
                "compound_id": self.compound_id,
                "index": self._counter,
                "kind": kind,
                "label": label,
                "paths": list(paths),
            }
            if extra:
                row["extra"] = dict(extra)
            manifest_path = os.path.join(self.compound_dir, "manifest.jsonl")
            with open(manifest_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception as exc:
            self._log_failure(f"manifest {label}", exc)

    def _log_failure(self, label: str, exc: Exception) -> None:
        """Log a debug-export failure without attempting another export."""
        if self.logger is not None:
            self.logger.debug(
                "%s visual debug %s failed: %s",
                self.compound_id, label, type(exc).__name__,
            )

    def _manifest_event(
        self,
        kind: str,
        label: str,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        self._counter += 1
        self._manifest(kind, label, [], extra)

    def _write_checkpoint(
        self,
        kind: str,
        label: str,
        ext: str,
        write,
        extra: Optional[Mapping[str, object]] = None,
        pH: Optional[float] = None,
        state_id: Optional[str] = None,
    ) -> str:
        path = self._path(label, ext, pH, state_id)
        write(path)
        self._manifest(kind, label, [path], extra)
        return path

    def _record_failure(self, label: str, exc: Exception) -> None:
        self._log_failure(f"checkpoint {label}", exc)
        self.note(f"{label}_export_failed", f"{type(exc).__name__}: {exc}")

    def note(
        self,
        label: str,
        message: str,
        extra: Optional[Mapping[str, object]] = None,
        pH: Optional[float] = None,
        state_id: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        extra_map = extra or {}
        payload = {"message": message.rstrip()}
        if state_id is not None:
            payload["state_id"] = state_id
        resolved_ph = pH if pH is not None else _coerce_ph(extra_map.get("pH"))
        if resolved_ph is not None:
            payload["pH"] = f"{resolved_ph:.1f}"
        payload.update(extra_map) # type: ignore
        self._manifest_event("note", label, payload)

    def json_note(
        self,
        label: str,
        payload: Mapping[str, object],
        pH: Optional[float] = None,
        state_id: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        extra = dict(payload)
        if pH is not None:
            extra["pH"] = f"{pH:.1f}"
        if state_id is not None:
            extra["state_id"] = state_id
        self._manifest_event("json", label, extra)

    def ccd_input(self, comp: CCDCompound, label: str = "input_ccs") -> None:
        if not self.enabled:
            return
        if label in self._seen_labels:
            return
        self._seen_labels.add(label)
        try:
            self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                lambda path: write_ccd_comp_to_mmcif(comp, path),
                {"source": "CCD parser"},
            )
        except Exception as exc:
            self._record_failure(label, exc)

    def rdkit_from_ccd(
        self,
        comp: CCDCompound,
        mol: Optional[Chem.Mol],
        label: str = "rdkit_loaded",
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        if not self.enabled or mol is None:
            return
        if label in self._seen_labels:
            return
        self._seen_labels.add(label)
        try:
            mol3d, warnings = mol_with_ccd_coordinates(comp, mol)
            meta = {
                "source": "build_rdkit_mol_from_ccd topology with CCD coordinates for visualization"
            }
            if extra:
                meta.update(extra) # type: ignore
            if warnings:
                meta["coordinate_warnings"] = ";".join(warnings)
            self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                lambda path: write_rdkit_mol_to_mmcif(
                    mol=mol3d,
                    compound_id=comp.ccd_id,
                    out_path=path,
                    checkpoint=label,
                    metadata=meta,
                ),
                meta,
            )
        except Exception as exc:
            self._record_failure(label, exc)

    def ccd_state(
        self,
        comp: CCDCompound,
        state_id: str,
        label: str = "final_state_ccd_coordinates",
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        if not self.enabled or not state_id:
            return
        try:
            meta = {"state_id": state_id, "source": "CCD parser coordinates"}
            if extra:
                meta.update(extra) # type: ignore
            self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                lambda path: write_ccd_comp_to_mmcif(comp, path),
                meta,
                state_id=state_id,
            )
        except Exception as exc:
            self._record_failure(label, exc)

    def smiles(
        self,
        label: str,
        smiles: Optional[str],
        pH: Optional[float] = None,
        mol: Optional[Chem.Mol] = None,
        extra: Optional[Mapping[str, object]] = None,
        state_id: Optional[str] = None,
    ) -> None:
        if not self.enabled or not smiles:
            return
        meta = {"smiles": smiles}
        if extra:
            meta.update(extra) # type: ignore
        if pH is not None:
            meta["pH"] = f"{pH:.1f}"
        if state_id is not None:
            meta["state_id"] = state_id
        self._manifest_event("smiles", label, meta)

    def mol3d(
        self,
        label: str,
        mol: Optional[Chem.Mol],
        compound_id: Optional[str] = None,
        pH: Optional[float] = None,
        metadata: Optional[Mapping[str, object]] = None,
        name_overrides: Optional[Dict[int, str]] = None,
        state_id: Optional[str] = None,
        unplaced_atom_indices: Collection[int] = (),
    ) -> None:
        if not self.enabled or mol is None:
            return
        try:
            resolved_state_id = state_id or (
                str(metadata.get("state_id")) if metadata and metadata.get("state_id") else None
            )
            self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                lambda path: write_rdkit_mol_to_mmcif(
                    mol,
                    compound_id or self.compound_id,
                    path,
                    label,
                    metadata=metadata,
                    name_overrides=name_overrides,
                    unplaced_atom_indices=unplaced_atom_indices,
                ),
                metadata,
                pH,
                resolved_state_id,
            )
        except Exception as exc:
            self._record_failure(label, exc)

    def write_mmcif_handoff(
        self,
        label: str,
        write,
        extra: Optional[Mapping[str, object]] = None,
        pH: Optional[float] = None,
        state_id: Optional[str] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            return self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                write,
                extra,
                pH,
                state_id,
            )
        except Exception as exc:
            self._record_failure(label, exc)
            return None

    def template_xyz(
        self,
        label: str,
        atom_xyz: Optional[Mapping[str, Tuple[float, float, float]]],
        element_by_atom: Mapping[str, str],
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        if not self.enabled or not atom_xyz:
            return
        try:
            self._write_checkpoint(
                "mmcif",
                label,
                "cif",
                lambda path: self._write_named_xyz_mmcif(
                    path, label, atom_xyz, element_by_atom, extra
                ),
                extra,
            )
        except Exception as exc:
            self._record_failure(label, exc)

    def _write_named_xyz_mmcif(
        self,
        out_path: str,
        label: str,
        atom_xyz: Mapping[str, Tuple[float, float, float]],
        element_by_atom: Mapping[str, str],
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        doc = gemmi.cif.Document()
        block_name = _safe_token(f"{self.compound_id}_{label}", max_len=90)
        block = doc.add_new_block(block_name)
        block.set_pair("_entry.id", block_name)
        block.set_pair("_software.name", "visual_debug_template_xyz")
        dbg = block.init_loop("_ring_visual_debug.", ["key", "value"])
        dbg.add_row(["checkpoint", _cif_text(label)])
        for key, value in sorted((extra or {}).items()):
            dbg.add_row([str(key), _cif_text(value)])
        atom_site = block.init_loop(
            "_atom_site.",
            [
                "group_PDB", "id", "type_symbol", "label_atom_id",
                "label_alt_id", "label_comp_id", "label_asym_id",
                "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code",
                "Cartn_x", "Cartn_y", "Cartn_z",
                "occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num",
            ],
        )
        for serial, atom_name in enumerate(sorted(atom_xyz), start=1):
            xyz = atom_xyz[atom_name]
            elem = normalize_element_symbol(element_by_atom.get(atom_name, ""))
            if not elem:
                elem = "C"
            atom_site.add_row([
                "ATOM", str(serial), elem, normalize_ccd_atom_name(atom_name),
                ".", self.compound_id, "A", "1", "1", "?",
                f"{float(xyz[0]):.4f}", f"{float(xyz[1]):.4f}", f"{float(xyz[2]):.4f}",
                "1.00", "0.00", "1",
            ])
        doc.write_file(out_path)
