"""
PyMOL-based geometry extraction.
When PyMOL is available, hydrogen geometry (bond length, bond angle, dihedral)
is measured from structures loaded into PyMOL.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem

from .hbond import augment_special_acceptors_from_comp
from .models import CCDCompound
from .utils import (
    is_hydrogen_symbol,
    normalize_ccd_atom_name,
    normalize_element_symbol,
    rdkit_atom_name_for_export,
    selected_ccd_coordinate_attr,
    sha1_hex,
)
from .visual_debug import write_ccd_comp_to_mmcif, write_rdkit_mol_to_mmcif

if TYPE_CHECKING:
    from .visual_debug import VisualDebugSession

# PyMOL is not mandatory. When missing, the script falls back to RDKit for geometry.
pymol_cmd: Any
try:
    from pymol import cmd as pymol_cmd
    _PYMOL_AVAILABLE = True
except Exception:
    pymol_cmd = None
    _PYMOL_AVAILABLE = False


# EXCEPTIONS

class PyMOLGeometryError(RuntimeError):
    """Raised when PyMOL geometry extraction cannot produce usable output."""


# LOW-LEVEL PYMOL HELPERS

def _pymol_heavy_neighbors_of(atom_index: int, obj_name: Optional[str] = None) -> list:
    """Return the heavy-atom neighbours of atom_index in a loaded PyMOL object."""
    if obj_name:
        scope = f"({obj_name}) and ! hydrogens"
        atom_sel = f"({obj_name}) and idx. {atom_index}"
    else:
        scope = "! hydrogens"
        atom_sel = f"idx. {atom_index}"
    atoms = pymol_cmd.get_model(f"{scope} and nbr. ({atom_sel})").atom
    if atoms:
        return atoms
    # Fallback: distance-based (handles cases where bonds may not be stored).
    try:
        return pymol_cmd.get_model(f"{scope} and within 1.9 of ({atom_sel})").atom
    except Exception:
        return []


def _pymol_atom_sort_key(atom) -> Tuple[int, str]:
    """Deterministic sort key for PyMOL heavy-atom reference choices."""
    return _heavy_atom_priority(
        element=getattr(atom, "symbol", "") or getattr(atom, "elem", ""),
        atom_name=getattr(atom, "name", ""),
    )


def _heavy_atom_priority(element: str, atom_name: str) -> Tuple[int, str]:
    """Shared sort priority for heavy-atom reference choices."""
    elem = normalize_element_symbol(element)
    normalized_name = normalize_ccd_atom_name(atom_name)
    try:
        atomic_number = (
            int(Chem.GetPeriodicTable().GetAtomicNumber(elem))
            if elem and elem != "*"
            else 0
        )
    except Exception:
        atomic_number = 0
    return (-atomic_number, normalized_name)


def _sorted_pymol_heavy_neighbors_of(
    atom_index: int,
    obj_name: str,
    exclude_indices: Set[int],
) -> list:
    """Return unique heavy neighbours in the same priority order as RDKit/CCD."""
    seen: Set[int] = set()
    out = []
    for atom in _pymol_heavy_neighbors_of(atom_index, obj_name=obj_name):
        idx = int(getattr(atom, "index", 0))
        if idx <= 0 or idx == atom_index or idx in exclude_indices or idx in seen:
            continue
        seen.add(idx)
        out.append(atom)
    out.sort(key=_pymol_atom_sort_key)
    return out


def _measure_best_pymol_geometry_for_h_given_a(
    obj_name: str,
    h_name: str,
    name_source: str,
    h_idx: Optional[int],
    a_name: str,
    a_idx: Optional[int],
    b_candidates: Sequence[Tuple[str, Optional[int]]],
    c_candidate_groups_for_b: Callable[
        [str, Optional[int]],
        Tuple[List[Tuple[str, int]], List[Tuple[str, int]]],
    ],
) -> dict:
    """
    Measure H geometry for a fixed bonded atom A, trying every B/C option.
    Candidates are traversed in deterministic priority order. The first supplied B
    remains the winner when it already produces an equally complete result.
    """
    from .geometry import select_best_h_geometry_entry

    base_entry = _blank_h_entry(h_name, name_source)
    base_entry["bonded_atom"] = a_name

    if h_idx is None or a_idx is None:
        return base_entry

    sel_h = f"({obj_name}) and idx. {h_idx}"
    sel_a = f"({obj_name}) and idx. {a_idx}"
    try:
        base_entry["bond_length"] = float(
            pymol_cmd.get_distance(sel_h, sel_a, quiet=1)
        )
    except Exception:
        base_entry["bond_length"] = None

    def measure_angle_for_b(b_idx: Optional[int]) -> Optional[float]:
        if b_idx is None:
            return None
        sel_b = f"({obj_name}) and idx. {b_idx}"
        try:
            return float(pymol_cmd.get_angle(sel_h, sel_a, sel_b, quiet=1))
        except Exception:
            return None

    def measure_dihedral_for_bc(
        b_idx: Optional[int], c_idx: int
    ) -> Optional[float]:
        if b_idx is None:
            return None
        sel_b = f"({obj_name}) and idx. {b_idx}"
        sel_c = f"({obj_name}) and idx. {c_idx}"
        try:
            return float(
                pymol_cmd.get_dihedral(sel_h, sel_a, sel_b, sel_c, quiet=1)
            )
        except Exception:
            return None

    return select_best_h_geometry_entry(
        base_entry=base_entry,
        b_candidates=b_candidates,
        c_candidate_groups_for_b=c_candidate_groups_for_b,
        measure_angle=measure_angle_for_b,
        measure_dihedral=measure_dihedral_for_bc,
    )


def _pymol_candidates_from_atoms(atoms: list) -> List[Tuple[str, int]]:
    """Convert PyMOL atom objects into normalized name/index candidates."""
    return [
        (normalize_ccd_atom_name(atom.name), int(atom.index))
        for atom in atoms
    ]


def _pymol_c_candidate_groups_for_b(
    obj_name: str,
    a_idx: int,
    b_idx: Optional[int],
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    if b_idx is None:
        return [], []
    primary_c_atoms = _sorted_pymol_heavy_neighbors_of(
        a_idx, obj_name, exclude_indices={int(b_idx)}
    )
    fallback_c_atoms = _sorted_pymol_heavy_neighbors_of(
        b_idx, obj_name, exclude_indices={int(a_idx)}
    )
    return (
        _pymol_candidates_from_atoms(primary_c_atoms),
        _pymol_candidates_from_atoms(fallback_c_atoms),
    )


def _bond_only_pymol_h_entry(
    obj_name: str,
    h_name: str,
    name_source: str,
    h_idx: Optional[int],
) -> dict:
    h_entry = _blank_h_entry(h_name, name_source)
    if h_idx is None:
        return h_entry
    first = _sorted_pymol_heavy_neighbors_of(
        int(h_idx), obj_name, exclude_indices=set()
    )
    if not first:
        return h_entry
    at1 = first[0]
    h_entry["bonded_atom"] = normalize_ccd_atom_name(at1.name)
    try:
        h_entry["bond_length"] = float(
            pymol_cmd.get_distance(
                f"({obj_name}) and idx. {int(h_idx)}",
                f"({obj_name}) and idx. {int(at1.index)}",
                quiet=1,
            )
        )
    except Exception:
        h_entry["bond_length"] = None
    return h_entry


def _measure_loaded_pymol_h_entry(
    obj_name: str,
    h_name: str,
    name_source: str,
    h_idx: Optional[int],
    on_missing_heavy_neighbor: Optional[Callable[[str], None]] = None,
    on_missing_angle_neighbor: Optional[Callable[[str], None]] = None,
) -> dict:
    h_entry = _blank_h_entry(h_name, name_source)
    if h_idx is None:
        return h_entry

    first = _sorted_pymol_heavy_neighbors_of(
        int(h_idx), obj_name, exclude_indices=set()
    )
    if not first:
        if on_missing_heavy_neighbor is not None:
            on_missing_heavy_neighbor(h_name)
        return h_entry

    at1 = first[0]
    a_name = normalize_ccd_atom_name(at1.name)
    a_idx = int(at1.index)
    b_atoms = _sorted_pymol_heavy_neighbors_of(
        a_idx, obj_name, exclude_indices=set()
    )
    if not b_atoms:
        if on_missing_angle_neighbor is not None:
            on_missing_angle_neighbor(str(at1.name))
        return _bond_only_pymol_h_entry(
            obj_name=obj_name,
            h_name=h_name,
            name_source=name_source,
            h_idx=h_idx,
        )

    b_candidates = _pymol_candidates_from_atoms(b_atoms)

    def c_candidate_groups_for_b(
        _b_name: str,
        b_idx: Optional[int],
    ) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
        return _pymol_c_candidate_groups_for_b(obj_name, a_idx, b_idx)

    return _measure_best_pymol_geometry_for_h_given_a(
        obj_name=obj_name,
        h_name=h_name,
        name_source=name_source,
        h_idx=h_idx,
        a_name=a_name,
        a_idx=a_idx,
        b_candidates=b_candidates,
        c_candidate_groups_for_b=c_candidate_groups_for_b,
    )


def _measure_loaded_pymol_geometry_entries(
    obj_name: str,
    h_specs: Sequence[Tuple[str, Optional[int], str]],
    heavy_atom_count: int,
    warn_if_dihedral_missing: Optional[Callable[[dict], None]] = None,
    on_missing_heavy_neighbor: Optional[Callable[[str], None]] = None,
    on_missing_angle_neighbor: Optional[Callable[[str], None]] = None,
) -> List[dict]:
    all_h_entries: List[dict] = []
    if heavy_atom_count <= 1:
        for h_name, h_idx, name_source in h_specs:
            h_entry = _bond_only_pymol_h_entry(
                obj_name=obj_name,
                h_name=h_name,
                name_source=name_source,
                h_idx=h_idx,
            )
            if warn_if_dihedral_missing is not None:
                warn_if_dihedral_missing(h_entry)
            all_h_entries.append(h_entry)
        return all_h_entries

    for h_name, h_idx, name_source in h_specs:
        h_entry = _measure_loaded_pymol_h_entry(
            obj_name=obj_name,
            h_name=h_name,
            name_source=name_source,
            h_idx=h_idx,
            on_missing_heavy_neighbor=on_missing_heavy_neighbor,
            on_missing_angle_neighbor=on_missing_angle_neighbor,
        )
        if warn_if_dihedral_missing is not None:
            warn_if_dihedral_missing(h_entry)
        all_h_entries.append(h_entry)
    return all_h_entries


def _pymol_name_to_index_map(obj_name: str) -> Dict[str, int]:
    """Map normalised CCD atom names to PyMOL atom indices for *obj_name*."""
    out: Dict[str, int] = {}
    for atom in pymol_cmd.get_model(f"({obj_name})").atom:
        nm = normalize_ccd_atom_name(getattr(atom, "name", ""))
        idx = int(getattr(atom, "index", 0))
        if not nm or idx <= 0:
            continue
        prev = out.get(nm)
        if prev is None or idx < prev:
            out[nm] = idx
    return out


def _rdkit_idx_to_pymol_atom_name(
    molH: Chem.Mol,
    hidx_to_name: Dict[int, Tuple[str, str]],
) -> Dict[int, str]:
    """
    Build RDKit-index -> expected PyMOL atom-name mapping used by CIF writer.
    """
    name_overrides = {h_idx: h_name for h_idx, (h_name, _) in hidx_to_name.items()}
    out: Dict[int, str] = {}
    for serial, atom in enumerate(molH.GetAtoms(), start=1):
        idx = atom.GetIdx()
        out[idx] = rdkit_atom_name_for_export(atom, serial, overrides=name_overrides)
    return out


def _register_rdkit_bonds_in_pymol_object(
    molH: Chem.Mol,
    obj_name: str,
    hidx_to_name: Dict[int, Tuple[str, str]],
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Register RDKit graph bonds in a loaded PyMOL object by atom-name mapping.
    """
    rd_idx_to_name = _rdkit_idx_to_pymol_atom_name(molH, hidx_to_name)
    name_to_pym_idx = _pymol_name_to_index_map(obj_name)

    made = 0
    skipped = 0
    for b in molH.GetBonds():
        n1 = rd_idx_to_name.get(b.GetBeginAtomIdx())
        n2 = rd_idx_to_name.get(b.GetEndAtomIdx())
        if not n1 or not n2:
            skipped += 1
            continue
        i1 = name_to_pym_idx.get(n1)
        i2 = name_to_pym_idx.get(n2)
        if i1 is None or i2 is None:
            skipped += 1
            continue
        try:
            pymol_cmd.bond(
                f"({obj_name}) and idx. {i1}",
                f"({obj_name}) and idx. {i2}",
            )
            made += 1
        except Exception:
            # Duplicate/invalid bond commands are non-fatal.
            continue

    if logger is not None:
        logger.debug(
            "%s: registered RDKit bonds in PyMOL object (made=%d, skipped=%d)",
            obj_name, made, skipped,
        )


def _build_pymol_object_from_ccd_atoms(
    comp: CCDCompound,
    obj_name: str,
    logger: logging.Logger,
) -> bool:
    """
    Build a PyMOL object directly from CCD atoms/bonds.
    This is the fallback when PyMOL fails to load the generated mmCIF handoff.
    """
    coord_attr = selected_ccd_coordinate_attr(comp)
    trace_failures = logger.isEnabledFor(logging.DEBUG)
    created = 0
    missing_xyz = 0
    atom_create_failures = 0

    for atom_id, atom in comp.atoms.items():
        elem = normalize_element_symbol(atom.element)
        if not elem or elem == "*":
            continue

        xyz = getattr(atom, coord_attr)
        if xyz is None:
            missing_xyz += 1
            continue
        try:
            pymol_cmd.pseudoatom(
                object=obj_name,
                name=normalize_ccd_atom_name(atom_id),
                elem=elem,
                pos=list(xyz),
                resn=comp.ccd_id,
                chain="A",
                resi="1",
            )
            created += 1
        except Exception as exc:
            atom_create_failures += 1
            if trace_failures:
                logger.debug(
                    "%s: in-memory PyMOL atom creation failed for atom=%s elem=%s coord_source=%s exc=%s",
                    comp.ccd_id,
                    normalize_ccd_atom_name(atom_id),
                    elem,
                    coord_attr,
                    repr(exc),
                )
            continue

    if created == 0:
        logger.info(
            "%s: in-memory PyMOL build failed: no atoms with valid coordinates",
            comp.ccd_id,
        )
        return False

    name_to_idx = _pymol_name_to_index_map(obj_name)
    missing_bond_atoms = 0
    bonded = 0
    bond_create_failures = 0
    for b in comp.bonds:
        a1 = normalize_ccd_atom_name(b.atom_id_1)
        a2 = normalize_ccd_atom_name(b.atom_id_2)
        i1 = name_to_idx.get(a1)
        i2 = name_to_idx.get(a2)
        if i1 is None or i2 is None:
            missing_bond_atoms += 1
            continue
        try:
            pymol_cmd.bond(
                f"({obj_name}) and idx. {i1}",
                f"({obj_name}) and idx. {i2}",
            )
            bonded += 1
        except Exception as exc:
            bond_create_failures += 1
            if trace_failures:
                logger.debug(
                    "%s: in-memory PyMOL bond creation failed for bond=%s-%s idx=%s-%s exc=%s",
                    comp.ccd_id,
                    a1,
                    a2,
                    i1,
                    i2,
                    repr(exc),
                )
            continue

    if missing_xyz:
        logger.info(
            "%s: in-memory PyMOL build skipped %d atom(s) without coordinates",
            comp.ccd_id, missing_xyz,
        )
    if atom_create_failures:
        logger.info(
            "%s: in-memory PyMOL build had %d atom creation failure(s)",
            comp.ccd_id, atom_create_failures,
        )
    if missing_bond_atoms:
        logger.info(
            "%s: in-memory PyMOL build skipped %d bond(s) with missing atom indices",
            comp.ccd_id, missing_bond_atoms,
        )
    if bond_create_failures:
        logger.info(
            "%s: in-memory PyMOL build had %d bond creation failure(s)",
            comp.ccd_id, bond_create_failures,
        )
    logger.info(
        "%s: in-memory PyMOL build created %d atom(s), %d bond(s) using %s",
        comp.ccd_id, created, bonded, coord_attr,
    )
    return True


def _pymol_hbond_sites_from_object(
    obj_name: str,
) -> Tuple[List[str], List[str]]:
    """Extract H-bond donor/acceptor heavy-atom names from obj_name in PyMOL."""
    donors: Set[str] = set()
    acceptors: Set[str] = set()
    for atom in pymol_cmd.get_model(f"({obj_name}) and donors and ! hydrogens").atom:
        nm = normalize_ccd_atom_name(getattr(atom, "name", ""))
        if nm:
            donors.add(nm)
    for atom in pymol_cmd.get_model(f"({obj_name}) and acceptors and ! hydrogens").atom:
        nm = normalize_ccd_atom_name(getattr(atom, "name", ""))
        if nm:
            acceptors.add(nm)
    return sorted(donors), sorted(acceptors)


def _ccd_h_bonded_atom_map(comp: CCDCompound) -> Dict[str, str]:
    """Return direct CCD H-name -> prioritized bonded heavy-atom name."""
    candidates: Dict[str, List[str]] = {}
    for bond in comp.bonds:
        a1 = normalize_ccd_atom_name(bond.atom_id_1)
        a2 = normalize_ccd_atom_name(bond.atom_id_2)
        atom1 = comp.atoms.get(a1)
        atom2 = comp.atoms.get(a2)
        if atom1 is None or atom2 is None:
            continue
        atom1_is_h = is_hydrogen_symbol(atom1.element)
        atom2_is_h = is_hydrogen_symbol(atom2.element)
        if atom1_is_h == atom2_is_h:
            continue
        h_name, heavy_name = (a1, a2) if atom1_is_h else (a2, a1)
        candidates.setdefault(h_name, []).append(heavy_name)

    out: Dict[str, str] = {}
    for h_name, heavy_names in candidates.items():
        heavy_names.sort(
            key=lambda name: _heavy_atom_priority(
                comp.atoms[name].element,
                name,
            )
        )
        out[h_name] = heavy_names[0]
    return out


# FIXED CCD PATH: CCD DIRECT INTO PYMOL

def extract_fixed_ccd_pymol_geometry_and_hbond(
    comp: CCDCompound,
    logger: logging.Logger,
    visual_debug: Optional["VisualDebugSession"] = None,
) -> Tuple[List[dict], List[str], List[str]]:
    """
    For fixed-CCD export: load CCD coordinates into PyMOL and extract
    H geometry plus donor/acceptor names from the CCD structure itself.
    Returns (all_h_entries, donors, acceptors). All three are empty on
    failure or when PyMOL is unavailable.
    """
    if not _PYMOL_AVAILABLE:
        logger.info(
            "%s: PyMOL unavailable for fixed CCD direct extraction", comp.ccd_id
        )
        return [], [], []

    tmp_path: Optional[str] = None
    def write_fixed_ccd_handoff(path: str) -> str:
        return write_ccd_comp_to_mmcif(comp, path)

    cif_path = (
        visual_debug.write_mmcif_handoff(
            "fixed_ccd_pymol_handoff",
            write_fixed_ccd_handoff,
        )
        if visual_debug is not None
        else None
    )
    if cif_path is None:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".cif", delete=False, prefix=f"{comp.ccd_id}_ccd_"
        ) as tf:
            tmp_path = tf.name
        cif_path = tmp_path
        write_fixed_ccd_handoff(cif_path)

    obj_name = f"_ccd_{comp.ccd_id}_{sha1_hex(comp.ccd_id)[:8]}"
    all_h_entries: List[dict] = []
    donors_ccd: List[str] = []
    acceptors_ccd: List[str] = []
    loaded_from_cif = False

    try:
        try:
            pymol_cmd.load(cif_path, obj_name, quiet=1)
            loaded_from_cif = True
        except Exception as exc:
            logger.info(
                "%s: CCD mmCIF load failed (%s); trying in-memory PyMOL build fallback",
                comp.ccd_id, type(exc).__name__,
            )
            try:
                ok = _build_pymol_object_from_ccd_atoms(comp, obj_name, logger)
            except Exception as inner_exc:
                logger.info(
                    "%s: in-memory PyMOL build fallback failed: %s",
                    comp.ccd_id, type(inner_exc).__name__,
                )
                return [], [], []
            if not ok:
                return [], [], []

        name_to_idx = _pymol_name_to_index_map(obj_name)

        # Ensure PyMOL connectivity matches the CCD bond graph.
        if loaded_from_cif:
            for b in comp.bonds:
                a1 = normalize_ccd_atom_name(b.atom_id_1)
                a2 = normalize_ccd_atom_name(b.atom_id_2)
                i1 = name_to_idx.get(a1)
                i2 = name_to_idx.get(a2)
                if i1 is None or i2 is None:
                    continue
                try:
                    pymol_cmd.bond(
                        f"({obj_name}) and idx. {i1}",
                        f"({obj_name}) and idx. {i2}",
                    )
                except Exception:
                    pass

        hydrogens = [
            (
                normalize_ccd_atom_name(atom_id),
                name_to_idx.get(normalize_ccd_atom_name(atom_id)),
                "ccd",
            )
            for atom_id, atom in comp.atoms.items()
            if is_hydrogen_symbol(atom.element)
        ]
        heavy_atoms = pymol_cmd.get_model(f"({obj_name}) and ! hydrogens").atom
        all_h_entries = _measure_loaded_pymol_geometry_entries(
            obj_name=obj_name,
            h_specs=hydrogens,
            heavy_atom_count=len(heavy_atoms),
        )
        ccd_h_bonded_atom = _ccd_h_bonded_atom_map(comp)
        for h_entry, (h_name, h_idx, _name_source) in zip(all_h_entries, hydrogens):
            if h_idx is not None or h_entry.get("bonded_atom") is not None:
                continue
            bonded_atom = ccd_h_bonded_atom.get(h_name)
            if bonded_atom is not None:
                h_entry["bonded_atom"] = bonded_atom

        try:
            donors_ccd, acceptors_ccd = _pymol_hbond_sites_from_object(obj_name)
            acceptors_augmented = set(acceptors_ccd)
            augment_special_acceptors_from_comp(comp, acceptors_augmented)
            acceptors_ccd = sorted(acceptors_augmented)
        except Exception as exc:
            logger.info(
                "%s: PyMOL donor/acceptor extraction failed: %s",
                comp.ccd_id, type(exc).__name__,
            )

    except Exception as exc:
        logger.info(
            "%s: fixed CCD PyMOL extraction failed: %s",
            comp.ccd_id, type(exc).__name__,
        )
        return [], [], []

    finally:
        try:
            if _PYMOL_AVAILABLE:
                pymol_cmd.delete(obj_name)
        except Exception:
            pass

        if tmp_path is not None:
            _try_unlink(tmp_path)

    return all_h_entries, donors_ccd, acceptors_ccd


# STANDARD PATH: RDKIT CONFORMER → CIF → PYMOL

def measure_geometry_from_cif_pymol(
    molH: Chem.Mol,
    compound_id: str,
    state_id: str,
    protonation_source: str,
    conformer_method: str,
    hidx_to_name: Dict[int, Tuple[str, str]],
    logger: logging.Logger,
    visual_debug: Optional["VisualDebugSession"] = None,
    visual_state_id: Optional[str] = None,
    smiles_canonical: Optional[str] = None,
) -> List[dict]:
    """
    Write or retain an mmCIF handoff for the given state, load it into PyMOL, and
    measure H geometry (bond length, bond angle, dihedral) for every H.
    - angle: H - A - B  (first heavy neighbour of A)
    - dihedral: H - A - B - C  (second heavy neighbour of A, or first
      heavy neighbour of B that is not A as a fallback)
    Returns a list of per-H geometry dicts.
    """
    if not _PYMOL_AVAILABLE:
        return []

    tmp_path: Optional[str] = None
    obj_name = f"_ph_{compound_id}_{state_id}"

    try:
        # Write the PyMOL handoff mmCIF.
        try:
            debug_state_id = str(visual_state_id) if visual_state_id is not None else state_id
            checkpoint_label = f"state_{debug_state_id}_PyMOL"
            metadata = {
                "state_id": state_id,
                "protonation_source": protonation_source,
                "conformer_method": conformer_method,
            }
            if debug_state_id != state_id:
                metadata["final_json_state_id"] = debug_state_id
            if smiles_canonical:
                metadata["smiles_canonical"] = smiles_canonical
            name_overrides = {
                h_idx: h_name for h_idx, (h_name, _) in hidx_to_name.items()
            }

            def write_geometry_handoff(path: str) -> str:
                return write_rdkit_mol_to_mmcif(
                    mol=molH,
                    compound_id=compound_id,
                    out_path=path,
                    checkpoint=checkpoint_label,
                    metadata=metadata,
                    name_overrides=name_overrides,
                )

            actual_cif = (
                visual_debug.write_mmcif_handoff(
                    checkpoint_label,
                    write_geometry_handoff,
                    extra=metadata,
                    state_id=debug_state_id,
                )
                if visual_debug is not None
                else None
            )
            if actual_cif is None:
                with tempfile.NamedTemporaryFile(
                    "w", suffix=".cif", delete=False,
                    prefix=f"{compound_id}_{state_id}_",
                ) as tf:
                    tmp_path = tf.name
                actual_cif = tmp_path
                write_rdkit_mol_to_mmcif(
                    mol=molH,
                    compound_id=compound_id,
                    out_path=actual_cif,
                    checkpoint=checkpoint_label,
                    metadata=metadata,
                    name_overrides=name_overrides,
                )
        except Exception as exc:
            logger.debug(
                "%s %s: CIF write for PyMOL failed: %s", compound_id, state_id, exc
            )
            raise PyMOLGeometryError(
                f"CIF write for PyMOL failed: {type(exc).__name__}"
            ) from exc

        # Load into PyMOL.
        try:
            pymol_cmd.load(actual_cif, obj_name, quiet=1)
        except Exception as exc:
            logger.debug(
                "%s %s: PyMOL load failed: %s", compound_id, state_id, exc
            )
            raise PyMOLGeometryError(
                f"PyMOL load failed: {type(exc).__name__}"
            ) from exc

        # Ensure PyMOL has full graph connectivity from RDKit.
        _register_rdkit_bonds_in_pymol_object(
            molH=molH,
            obj_name=obj_name,
            hidx_to_name=hidx_to_name,
            logger=logger,
        )

        # Collect atoms from the loaded object
        hydrogens = pymol_cmd.get_model(f"({obj_name}) and hydrogens").atom
        heavy_atoms = pymol_cmd.get_model(f"({obj_name}) and ! hydrogens").atom

        hname_to_meta: Dict[str, Tuple[int, str]] = {
            normalize_ccd_atom_name(h_name): (h_idx, name_source)
            for h_idx, (h_name, name_source) in hidx_to_name.items()
        }

        def warn_if_dihedral_missing(h_entry: dict) -> None:
            if not h_entry.get("dihedral_defined", False):
                logger.debug(
                    "%s %s: no dihedral reference for H %s; null dihedral",
                    compound_id, state_id, h_entry["h_name"],
                )

        if not hydrogens:
            logger.info(
                "%s %s: no hydrogen atoms found in loaded state", compound_id, state_id
            )
            return []

        if len(heavy_atoms) <= 1:
            logger.info(
                "%s %s: <=1 heavy atom, emitting H entries without angle/dihedral geometry",
                compound_id, state_id,
            )

        def on_missing_heavy_neighbor(h_name: str) -> None:
            logger.debug(
                "%s %s: no heavy neighbour for H %s; keeping entry with null geometry",
                compound_id, state_id, h_name,
            )

        def on_missing_angle_neighbor(a_atom_name: str) -> None:
            logger.debug(
                "%s %s: no heavy neighbour for angle on %s; null angle/dihedral",
                compound_id, state_id, a_atom_name,
            )

        h_specs = [
            (
                normalize_ccd_atom_name(h.name),
                int(h.index),
                hname_to_meta.get(normalize_ccd_atom_name(h.name), (None, "pymol"))[1],
            )
            for h in hydrogens
        ]
        return _measure_loaded_pymol_geometry_entries(
            obj_name=obj_name,
            h_specs=h_specs,
            heavy_atom_count=len(heavy_atoms),
            warn_if_dihedral_missing=warn_if_dihedral_missing,
            on_missing_heavy_neighbor=on_missing_heavy_neighbor,
            on_missing_angle_neighbor=on_missing_angle_neighbor,
        )

    except Exception as exc:
        if isinstance(exc, PyMOLGeometryError):
            raise
        raise PyMOLGeometryError(str(exc)) from exc

    finally:
        try:
            pymol_cmd.delete(obj_name)
        except Exception:
            pass
        if tmp_path is not None:
            _try_unlink(tmp_path)


# PRIVATE HELPERS

def _blank_h_entry(h_name: str, name_source: str) -> dict:
    """Return an H geometry dict with all measurements set to null."""
    return {
        "h_name": h_name,
        "name_source": name_source,
        "bonded_atom": None,
        "bond_length": None,
        "angle_ref_atom": None,
        "dihedral_ref_atom": None,
        "bond_angle_deg": None,
        "dihedral_deg": None,
        "dihedral_defined": False,
    }


def _try_unlink(path: Optional[str]) -> None:
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass
