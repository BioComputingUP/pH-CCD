"""
Per-compound processing orchestrator. "CompoundProcessor" drives the full pipeline 
for a single compound:
    1. Choose the protonation strategy from the routed processing path.
    2. Set up a reusable 3D heavy-atom template from CCD coordinates when
    possible, otherwise from RDKit ETKDG.
    3. For each pH-grid point, generate a protonation state, map heavy atoms
    back to CCD names, and build a 3D conformer.
    4. Compute H-bond donor/acceptor assignments for each valid state
    (OpenBabel when available, RDKit otherwise).
    5. Retry or recover when needed: overlay fallback to plain molscrub,
    nearest-neighbor pH-gap propagation, or fixed CCD direct-geometry fallback
    if no valid pH-aware states are found.
    6. Build final per-state records by assigning CCD-style hydrogen names,
    measuring hydrogen geometry (PyMOL when available, RDKit otherwise, with
    CCD-specific recovery in some cases), and collecting charge annotations.
    7. Return the complete JSON-ready output record.
"""

from __future__ import annotations

import logging
import dataclasses
from typing import Callable, Dict, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Geometry import Point3D

from .atom_mapping import (
    assign_ccd_names,
    ccd_all_atom_ids,
)
from .constants import DeviationCode, ProtonationSource
from .geometry import (
    angle_deg,
    atom_priority,
    bond_length_angstrom,
    build_ccd_heavy_to_hnames,
    dihedral_deg,
    embed_single_conformer,
    select_best_h_geometry_entry,
)
from .hbond import compute_hbond_donors_acceptors_ccd
from .models import CCDCompound, ConformerPick
from .output import (
    build_state_records,
    make_fixed_ccd_output_record,
    make_none_ph_map,
    make_output_record,
)
from .protonation import (
    AminoAcidProtonationBuilder,
    MolscrubProtonation,
    NucleobaseProtonationOverlay,
    NucleotideProtonationBuilder,
)
from .routing import BiopolymerPkaKind, ProcessingRecoveryKind, ProcessingRoute, ProcessingRouteKind
from .visual_debug import VisualDebugSession
from .utils import normalize_ccd_atom_name, normalize_element_symbol, state_id_from_smiles


def fill_ph_map_gaps(
    ph_grid: List[float],
    ph_map: Dict[str, str],
) -> Tuple[Dict[str, str], int]:
    """Propagate nearest valid states into failed pH grid entries."""
    def has_state(pH: float) -> bool:
        return ph_map.get(f"{pH:.1f}") not in {None, "", "none"}

    valid_idx = [ # List of indexes where the pH point has a valid state
        i for i, pH in enumerate(ph_grid)
        if has_state(pH)
    ]
    if not ph_grid or not valid_idx:
        return ph_map, 0

    filled = 0
    for i, pH in enumerate(ph_grid):
        key = f"{pH:.1f}"
        if has_state(pH):
            continue

        left = next(
            (j for j in range(i - 1, -1, -1)
             if has_state(ph_grid[j])),
            None,
        )
        right = next(
            (j for j in range(i + 1, len(ph_grid))
             if has_state(ph_grid[j])),
            None,
        )
        if left is None and right is None:
            continue
        if left is None:
            best_j = right
        elif right is None:
            best_j = left
        else:
            dleft = abs(ph_grid[left] - pH)
            dright = abs(ph_grid[right] - pH)
            if dleft == dright:
                best_j = left if abs(ph_grid[left] - 7.0) <= abs(ph_grid[right] - 7.0) else right
            else:
                best_j = left if dleft < dright else right

        assert best_j is not None
        ph_map[key] = ph_map[f"{ph_grid[best_j]:.1f}"]
        filled += 1
    return ph_map, filled


@dataclasses.dataclass(frozen=True)
class ProtonatedState:
    mol: Chem.Mol
    smiles: str
    source_tag: str


class ProtonatorRetry(Exception):
    def __init__(self, next_protonator: "BaseProtonator") -> None:
        super().__init__("retry protonation with alternate protonator")
        self.next_protonator = next_protonator


class BaseProtonator: # template for the protonators
    engine_name = "molscrub" 

    def prepare(self, processor: "CompoundProcessor") -> None:
        pass 

    def protonate(
        self,
        processor: "CompoundProcessor",
        pH: float,
    ) -> Optional[ProtonatedState]:
        raise NotImplementedError

    def after_name_mapping(
        self,
        processor: "CompoundProcessor",
        state: ProtonatedState,
        pH: float,
    ) -> ProtonatedState:
        return state


class AminoAcidPkaProtonator(BaseProtonator):
    engine_name = "amino_acid_pka"

    def prepare(self, processor: "CompoundProcessor") -> None:
        processor.logger.info("%s: Using internal amino-acid pKa model", processor.comp.ccd_id)

    def protonate(
        self,
        processor: "CompoundProcessor",
        pH: float,
    ) -> Optional[ProtonatedState]:
        result = AminoAcidProtonationBuilder.build_state(
            processor.comp, processor.mol_ccd, pH, processor.logger
        )
        if result is None:
            processor.visual_debug.note(
                "amino_acid_pka_state_failed",
                "Internal amino-acid pKa model did not return a valid state.",
                {"pH": f"{pH:.1f}"},
            )
            return None
        mol, smiles = result
        processor.visual_debug.smiles(
            "amino_acid_pka_canonical_smiles",
            smiles,
            pH=pH,
            mol=mol,
            extra={"pH": f"{pH:.1f}", "source": ProtonationSource.AMINO_ACID_PKA_MODEL},
        )
        return ProtonatedState(mol, smiles, ProtonationSource.AMINO_ACID_PKA_MODEL)


class NucleotidePkaProtonator(BaseProtonator):
    engine_name = "nucleotide_pka"

    def prepare(self, processor: "CompoundProcessor") -> None:
        processor.logger.info("%s: Using internal nucleotide pKa model", processor.comp.ccd_id)

    def protonate(
        self,
        processor: "CompoundProcessor",
        pH: float,
    ) -> Optional[ProtonatedState]:
        result = NucleotideProtonationBuilder.build_state(
            processor.comp, processor.mol_ccd, pH, processor.logger
        )
        if result is None:
            processor.visual_debug.note(
                "nucleotide_pka_state_failed",
                "Internal nucleotide pKa model did not return a valid state.",
                {"pH": f"{pH:.1f}"},
            )
            return None
        mol, smiles = result
        processor.visual_debug.smiles(
            "nucleotide_pka_canonical_smiles",
            smiles,
            pH=pH,
            mol=mol,
            extra={"pH": f"{pH:.1f}", "source": ProtonationSource.NUCLEOTIDE_PKA_MODEL},
        )
        return ProtonatedState(mol, smiles, ProtonationSource.NUCLEOTIDE_PKA_MODEL)


class MolscrubProtonator(BaseProtonator):
    engine_name = "molscrub"

    def prepare(self, processor: "CompoundProcessor") -> None:
        processor._emit_molscrub_input_debug()
        processor.logger.debug("%s: Using molscrub pH model", processor.comp.ccd_id)

    def protonate(
        self,
        processor: "CompoundProcessor",
        pH: float,
    ) -> Optional[ProtonatedState]:
        molscrub_state = MolscrubProtonation.protonate(processor.ccd_template_noH, pH)
        if not molscrub_state.ok:
            processor.visual_debug.note(
                "molscrub_protonation_failed",
                "molscrub did not return a valid protonated state.",
                {"pH": f"{pH:.1f}", "error_kind": molscrub_state.error_kind},
            )
            return None

        mol = molscrub_state.mol_noH
        smiles = molscrub_state.canonical_smiles
        if mol is None or smiles is None:
            processor.visual_debug.note(
                "molscrub_protonation_failed",
                "molscrub returned an incomplete protonated state.",
                {"pH": f"{pH:.1f}", "error_kind": "molscrub_incomplete_output"},
            )
            return None

        processor.visual_debug.smiles(
            "molscrub_canonical_smiles",
            smiles,
            pH=pH,
            mol=mol,
            extra={"pH": f"{pH:.1f}", "source": ProtonationSource.MOLSCRUB, "stage": "molscrub_final"},
        )
        return ProtonatedState(mol, smiles, ProtonationSource.MOLSCRUB)


class MolscrubWithNucleobaseOverlayProtonator(MolscrubProtonator):
    engine_name = "molscrub_with_nucleobase_overlay"

    def __init__(self, base_id: str) -> None:
        self.base_id = base_id

    def prepare(self, processor: "CompoundProcessor") -> None:
        processor._emit_molscrub_input_debug()
        processor.logger.debug(
            "%s: Using biopolymer-like pH model with nucleobase overlay (%s)",
            processor.comp.ccd_id,
            self.base_id,
        )

    def after_name_mapping(
        self,
        processor: "CompoundProcessor",
        state: ProtonatedState,
        pH: float,
    ) -> ProtonatedState:
        overlay_state = NucleobaseProtonationOverlay.apply(
            state.mol,
            processor.mol_ccd,
            self.base_id,
            pH,
        )
        error_kind = overlay_state.error_kind
        if (
            not overlay_state.ok
            or overlay_state.mol_noH is None
            or overlay_state.canonical_smiles is None
        ):
            if error_kind is None:
                error_kind = "nucleobase_overlay_incomplete_output"
            processor._warn_deviation(
                DeviationCode.NUCLEOBASE_OVERLAY_FALLBACK_TO_MOLSCRUB,
                "nucleobase-only overlay failed for at least one pH state; retrying the full compound with plain molscrub protonation",
            )
            processor.visual_debug.note(
                "nucleobase_overlay_fallback_to_molscrub",
                "Overlay failed; the compound will be recomputed with plain molscrub only.",
                {"pH": f"{pH:.1f}", "base": self.base_id, "error_kind": error_kind},
            )
            processor.logger.info(
                "%s: overlay failed at pH=%.1f (%s); retrying with plain molscrub",
                processor.comp.ccd_id,
                pH,
                error_kind,
            )
            raise ProtonatorRetry(MolscrubProtonator())

        smiles = overlay_state.canonical_smiles
        mol = overlay_state.mol_noH
        source_tag = ProtonationSource.BIOPOLYMER_LIKE_NUCLEOBASE_OVERLAY
        processor.visual_debug.smiles(
            f"{source_tag}_canonical_smiles",
            smiles,
            pH=pH,
            mol=mol,
            extra={
                "pH": f"{pH:.1f}",
                "source": source_tag,
                "stage": "post_ccd_name_mapping_overlay",
                "nucleobase_overlay_base": self.base_id,
            },
        )
        return ProtonatedState(mol, smiles, source_tag)


class CompoundProcessor:
    """
    Orchestrates the full protonation-state pipeline for one CCD compound.
    """

    def __init__(
        self,
        comp: CCDCompound,
        mol_ccd: Chem.Mol,
        pH_grid: List[float],
        seed: int,
        logger: logging.Logger,
        deviation_warn: Optional[Callable[[str, str], None]] = None,
        visual_debug: Optional[VisualDebugSession] = None,
        route: Optional[ProcessingRoute] = None,
    ) -> None:
        self.comp = comp
        self.mol_ccd = mol_ccd
        self.pH_grid = pH_grid
        self.seed = seed
        self.logger = logger
        self._deviation_warn = deviation_warn
        self.visual_debug = visual_debug or VisualDebugSession.disabled()
        self.route = route

        # Pre-compute helpers that stay constant across all pH values.
        self.ccd_template_noH = Chem.RemoveHs(Chem.Mol(mol_ccd))
        self.idx_to_ccd_name: Dict[int, str] = {
            a.GetIdx(): (
                normalize_ccd_atom_name(a.GetProp("ccd_name"))
                if a.HasProp("ccd_name")
                else f"UNK{a.GetIdx()}"
            )
            for a in self.ccd_template_noH.GetAtoms()
        }
        self.forbidden_ids = ccd_all_atom_ids(comp)
        self.ccd_heavy_to_hnames = build_ccd_heavy_to_hnames(mol_ccd)
        self.ccd_model_atom_xyz, self.ccd_ideal_atom_xyz = self._build_ccd_atom_xyz()
        # State tracking across the pH loop.
        self.state_cache: Dict[str, Chem.Mol] = {}
        self.state_smiles: Dict[str, str] = {}
        self.pick_cache: Dict[str, Optional[ConformerPick]] = {}
        self.template_heavy_xyz: Optional[Dict[str, Tuple[float, float, float]]] = None
        self.template_coord_source = "unknown"
        self.ph_map: Dict[str, str] = {}
        self.discovered_states: Dict[str, Set[float]] = {}
        self._visual_debug_final_state_id_by_state_id: Dict[str, str] = {}

        self._setup_geometry_template()
    
    def _warn_deviation(self, code: str, message: str) -> None:
        """
        Emit a structured warning for a normal-path deviation.
        When a worker-level callback is provided, deduplication and formatting
        are handled there; otherwise this falls back to a regular warning.
        """
        if self._deviation_warn is not None:
            self._deviation_warn(code, message)
        else:
            self.logger.warning("%s: %s", self.comp.ccd_id, message)

    # SETUP

    def _build_ccd_atom_xyz(
        self,
    ) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[str, Tuple[float, float, float]]]:
        """
        Collect CCD coordinates split by source frame (model/ideal).
        """
        model_xyz: Dict[str, Tuple[float, float, float]] = {}
        ideal_xyz: Dict[str, Tuple[float, float, float]] = {}
        for atom_id, atom in self.comp.atoms.items():
            if atom.model_xyz is not None:
                model_xyz[atom_id] = atom.model_xyz
            if atom.ideal_xyz is not None:
                ideal_xyz[atom_id] = atom.ideal_xyz
        return model_xyz, ideal_xyz

    def _use_ccd_geometry_template(
        self,
        heavy_xyz: Dict[str, Tuple[float, float, float]],
        kind: str,
        element_by_atom: Dict[str, str],
    ) -> None:
        source = f"CCD {kind} coordinates"  # For debugging
        self.template_heavy_xyz = heavy_xyz
        self.template_coord_source = f"ccd_{kind}"  # Metadata
        self.logger.debug(
            "%s: Using %s as geometry template", self.comp.ccd_id, source
        )
        self.visual_debug.template_xyz(
            f"geometry_template_{kind}",
            heavy_xyz,
            element_by_atom,
            {"source": source},
        )

    def _setup_geometry_template(self) -> None:
        """
        Establish a set of heavy-atom 3-D coordinates to be reused across all
        protonation states (avoids re-running ETKDG for every state).
        Preference order:
        1. CCD ideal/model coordinates.
        2. ETKDG conformer from the template molecule.
        """
        required_names = [
            normalize_ccd_atom_name(a.GetProp("ccd_name"))
            for a in self.ccd_template_noH.GetAtoms()
            if a.GetAtomicNum() != 1 and a.HasProp("ccd_name")
        ]
        element_by_atom = {  # For debug
            normalize_ccd_atom_name(atom_id): normalize_element_symbol(atom.element)
            for atom_id, atom in self.comp.atoms.items()
        }

        model_heavy_xyz: Dict[str, Tuple[float, float, float]] = {
            atom_id: xyz
            for atom_id, xyz in self.ccd_model_atom_xyz.items()
            if normalize_element_symbol(self.comp.atoms[atom_id].element).upper() != "H"
        }
        ideal_heavy_xyz: Dict[str, Tuple[float, float, float]] = {
            atom_id: xyz
            for atom_id, xyz in self.ccd_ideal_atom_xyz.items()
            if normalize_element_symbol(self.comp.atoms[atom_id].element).upper() != "H"
        }

        for heavy_xyz, kind in (
            (ideal_heavy_xyz, "ideal"),
            (model_heavy_xyz, "model"),
        ):
            if required_names and all(name in heavy_xyz for name in required_names):
                self._use_ccd_geometry_template(heavy_xyz, kind, element_by_atom)
                return

        # Fallback attempt: ETKDG on the heavy-atom template.
        template_pick = embed_single_conformer(self.ccd_template_noH, seed=self.seed)
        if template_pick is None:
            self._warn_deviation(
                DeviationCode.RDKIT_ETKDG_TEMPLATE_FAILED,
                "CCD coordinate template was unavailable and RDKit ETKDG could not generate a reusable geometry template from the original CCD topology",
            )
            return

        try:
            conf_t = template_pick.molH.GetConformer(0)  # Get the generated conformer
            xyz_map: Dict[str, Tuple[float, float, float]] = {}
            for a in template_pick.molH.GetAtoms():
                if a.GetAtomicNum() == 1 or not a.HasProp("ccd_name"):
                    continue
                p = conf_t.GetAtomPosition(a.GetIdx())
                xyz_map[normalize_ccd_atom_name(a.GetProp("ccd_name"))] = (
                    float(p.x), float(p.y), float(p.z)
                )
            if xyz_map:
                self.template_heavy_xyz = xyz_map
                self.template_coord_source = "rdkit_etkdg"
                self._warn_deviation(
                    DeviationCode.RDKIT_ETKDG_GEOMETRY_FALLBACK,
                    "CCD coordinate template was unavailable; using a reusable RDKit ETKDG geometry template generated from the original CCD topology",
                )
                self.visual_debug.template_xyz(
                    "geometry_template_rdkit_etkdg",
                    self.template_heavy_xyz,
                    element_by_atom,
                    {
                        "source": "RDKit ETKDG fallback",
                        "seed": self.seed,
                        "method": template_pick.method,
                    },
                )
        except Exception:
            self._warn_deviation(
                DeviationCode.RDKIT_ETKDG_TEMPLATE_FAILED,
                "CCD coordinate template was unavailable and RDKit ETKDG template extraction failed",
            )

    # CONFORMER MANAGEMENT

    def _build_conformer_pick(
        self,
        m: Chem.Mol,  # Protonation state, heavy atoms with names
    ) -> Optional[ConformerPick]:
        """Build a 3-D explicit-H conformer for an already named heavy-atom state."""
        pick: Optional[ConformerPick] = None

        if self.template_heavy_xyz is not None:
            try:
                m_seed = Chem.Mol(m)
                conf = Chem.Conformer(m_seed.GetNumAtoms())
                success = True
                for a in m_seed.GetAtoms():
                    if a.GetAtomicNum() == 1:
                        continue
                    if not a.HasProp("ccd_name"):
                        success = False
                        break
                    xyz = self.template_heavy_xyz.get(
                        normalize_ccd_atom_name(a.GetProp("ccd_name"))
                    )
                    if xyz is None:
                        success = False
                        break
                    conf.SetAtomPosition(a.GetIdx(), Point3D(xyz[0], xyz[1], xyz[2]))

                if success:
                    m_seed.RemoveAllConformers()
                    m_seed.AddConformer(conf, assignId=True)
                    molH = Chem.AddHs(m_seed, addCoords=True)
                    transfer_method = (
                        "rdkit_template_transfer"
                        if self.template_coord_source == "rdkit_etkdg"
                        else "ccd_template_transfer"
                    )
                    pick = ConformerPick(
                        molH=molH,
                        method=transfer_method,
                        seed=self.seed,
                    )
            except Exception:
                pick = None

        if pick is None:
            return None

        molH = pick.molH
        for a in m.GetAtoms():
            if a.GetAtomicNum() != 1 and a.HasProp("ccd_name"):
                molH.GetAtomWithIdx(a.GetIdx()).SetProp(
                    "ccd_name", normalize_ccd_atom_name(a.GetProp("ccd_name"))
                )
        return pick

    def _ensure_conformer(self, state_id: str) -> Optional[ConformerPick]:
        """
        Return (or build) the 3-D conformer for a protonation state identified
        by *state_id*.
        The strategy is:
        1. Transfer heavy-atom coordinates from the geometry template.
        2. Return None when no reusable template can support this state.
        """
        if state_id in self.pick_cache:
            return self.pick_cache[state_id]

        m = self.state_cache.get(state_id)
        if m is None:
            self.pick_cache[state_id] = None
            return None

        pick = self._build_conformer_pick(m)
        if pick is None:
            self.pick_cache[state_id] = None
            return None
        self.pick_cache[state_id] = pick
        return pick

    def _emit_molscrub_input_debug(self) -> None:  # For visual debug
        """Write the shared heavy-atom input template used by molscrub."""
        if not self.visual_debug.enabled:
            return

        input_template = MolscrubProtonation.prepare_input_template(
            self.ccd_template_noH
        )
        if not input_template.ok or input_template.mol_noH is None:
            self.visual_debug.note(
                "molscrub_input_template_failed",
                "The molscrub input template could not be prepared.",
                {"error_kind": input_template.error_kind},
            )
            return

        canonical_smiles = input_template.canonical_smiles or ""
        metadata = {
            "source": "molscrub",
            "stage": "molscrub_input_template",
            "hydrogens": "removed",
            "num_atoms": input_template.mol_noH.GetNumAtoms(),
            "num_heavy_atoms": sum(
                1 for atom in input_template.mol_noH.GetAtoms()
                if atom.GetAtomicNum() != 1
            ),
        }
        atom_map_rows = []
        for atom in input_template.mol_noH.GetAtoms():
            atom_map_rows.append({
                "atom_index": atom.GetIdx(),
                "element": atom.GetSymbol(),
                "ccd_name": (
                    normalize_ccd_atom_name(atom.GetProp("ccd_name"))
                    if atom.HasProp("ccd_name")
                    else None
                ),
                "ccd_origin_idx": (
                    atom.GetIntProp("ccd_origin_idx")
                    if atom.HasProp("ccd_origin_idx")
                    else None
                ),
            })
        self.visual_debug.json_note(
            "molscrub_input_origin_metadata",
            {
                **metadata,
                "canonical_smiles": canonical_smiles,
                "atoms": atom_map_rows,
            },
        )
        self.visual_debug.smiles(
            "molscrub_input_canonical_smiles",
            canonical_smiles,
            mol=input_template.mol_noH,
            extra=metadata,
        )

    # STATE TRACKING

    def _reset_state_tracking(self) -> None:  # Important for re-tries
        """Clear all per-run protonation-state caches before a retry."""
        self.state_cache.clear()
        self.state_smiles.clear()
        self.pick_cache.clear()
        self.ph_map.clear()
        self.discovered_states.clear()
        self._visual_debug_final_state_id_by_state_id.clear()

    # PROTONATION STRATEGY + pH LOOP

    def _make_protonator(self) -> BaseProtonator:
        if self.route is None:
            raise RuntimeError("CompoundProcessor requires an explicit processing route")
        if self.route.kind == ProcessingRouteKind.CCD_DIRECT_FIXED:
            raise RuntimeError("Fixed CCD routes are handled before CompoundProcessor")

        if self.route.pka_kind == BiopolymerPkaKind.AMINO_ACID:
            return AminoAcidPkaProtonator()
        if self.route.pka_kind == BiopolymerPkaKind.NUCLEOTIDE:
            return NucleotidePkaProtonator()
        if self.route.overlay_base:
            return MolscrubWithNucleobaseOverlayProtonator(self.route.overlay_base)
        return MolscrubProtonator()

    def _run_ph_grid(self, protonator: BaseProtonator) -> Optional[BaseProtonator]:
        self._reset_state_tracking()
        protonator.prepare(self)

        for pH in self.pH_grid:
            key = f"{pH:.1f}"  # Format with one decimal
            state = protonator.protonate(self, pH)
            if state is None:
                self.logger.debug("%s pH=%.1f: protonation failed", self.comp.ccd_id, pH)
                self.ph_map[key] = "none"
                continue

            assign_ok, assign_mode = assign_ccd_names(
                state.mol, self.ccd_template_noH, self.idx_to_ccd_name
            )
            if assign_mode == "mcs_ambiguous":
                self._warn_deviation(
                    DeviationCode.MOLSCRUB_MCS_ATOM_NAME_AMBIGUITY,
                    "CCD atom naming recovered through MCS is ambiguous for this state; deterministic naming was kept but atom-resolved labels may be unreliable",
                )

            if not assign_ok:
                self.visual_debug.note(
                    "ccd_atom_name_mapping_failed",
                    "Heavy-atom mapping back to CCD atom names failed for this pH state.",
                    {"pH": f"{pH:.1f}", "source": state.source_tag, "smiles": state.smiles},
                )
                self.logger.debug(
                    "%s pH=%.1f: atom mapping failed", self.comp.ccd_id, pH
                )
                self.ph_map[key] = "none"
                continue

            try:
                state = protonator.after_name_mapping(self, state, pH)
            except ProtonatorRetry as retry:
                return retry.next_protonator

            pick = self._build_conformer_pick(state.mol)
            if pick is None:
                self.visual_debug.note(
                    "state_conformer_build_failed",
                    "3D conformer reconstruction failed for this pH state.",
                    {"pH": f"{pH:.1f}", "source": state.source_tag, "smiles": state.smiles},
                )
                self.logger.debug(
                    "%s pH=%.1f: conformer reconstruction failed", self.comp.ccd_id, pH
                )
                self.ph_map[key] = "none"
                continue

            donors_ccd, acceptors_ccd = compute_hbond_donors_acceptors_ccd(
                state.mol, self.logger, deviation_warn=self._warn_deviation
            )

            state.mol.SetProp("_hbond_donor_names", ",".join(donors_ccd) if donors_ccd else "")
            state.mol.SetProp("_hbond_acceptor_names", ",".join(acceptors_ccd) if acceptors_ccd else "")
            state.mol.SetProp("_ph_aware", "true")
            state.mol.SetProp("_protonation_source", state.source_tag)

            state_id = state_id_from_smiles(state.smiles)
            if state_id not in self.discovered_states:
                self.discovered_states[state_id] = set()
                self.logger.debug(
                    "%s: New state at pH=%.1f: %s (charge=%d)",
                    self.comp.ccd_id, pH, state.smiles, Chem.GetFormalCharge(state.mol),
                )
            self.discovered_states[state_id].add(pH)
            self.state_cache.setdefault(state_id, state.mol)
            self.state_smiles.setdefault(state_id, state.smiles)
            self.pick_cache.setdefault(state_id, pick)
            self.ph_map[key] = state_id

        return None

    def _recover_or_fill_states(self, engine_name: str) -> Optional[dict]:
        """
        Apply post-loop recovery and pH-gap filling.
        Returns a complete output record when processing switches to a fixed
        fallback path; otherwise returns None after any nearest-neighbor
        pH-gap propagation so normal pH-aware state assembly can continue.
        """
        if not self.state_cache:
            self._warn_deviation(
                DeviationCode.CCD_FALLBACK_NO_PROTONATION_STATES,
                "no usable protonation states with geometry found across the pH grid; using direct CCD->PyMOL fixed-state fallback",
            )
            return make_fixed_ccd_output_record(
                self.comp,
                self.pH_grid,
                engine_name,
                self.logger,
                recovery=ProcessingRecoveryKind.CCD_DIRECT_AFTER_NO_PROTONATION_STATES,
                visual_debug=self.visual_debug,
            )

        self.logger.info(
            "%s: Discovered %d unique state(s)", self.comp.ccd_id, len(self.discovered_states)
        )
        missing_keys_before = [
            f"{pH:.1f}"
            for pH in self.pH_grid
            if self.ph_map.get(f"{pH:.1f}") == "none"
        ]
        self.ph_map, filled = fill_ph_map_gaps(self.pH_grid, self.ph_map)
        if filled > 0:
            propagated_keys = [
                key for key in missing_keys_before
                if self.ph_map.get(key) != "none"
            ]
            self._warn_deviation(
                DeviationCode.PH_GAP_STATE_PROPAGATION,
                "one or more failed pH grid points were filled by nearest-neighbor state propagation",
            )
            self.logger.info(
                "%s: propagated nearest-neighbor states for %d failed pH point(s): %s",
                self.comp.ccd_id,
                len(propagated_keys),
                ", ".join(propagated_keys),
            )
            self.logger.debug(
                "%s: Filled %d pH gaps from neighbors", self.comp.ccd_id, filled
            )
            self.visual_debug.json_note(
                DeviationCode.PH_GAP_STATE_PROPAGATION,
                {
                    "message": "One or more failed pH grid points were filled by nearest-neighbor state propagation.",
                    "filled_count": filled,
                    "propagated_pH_points": [
                        {
                            "pH": float(key),
                            "pH_key": key,
                            "state_id": self.ph_map.get(key),
                        }
                        for key in propagated_keys
                    ],
                    "ph_map_after_propagation": self.ph_map,
                },
            )
        return None


    # MAIN ENTRY POINT

    def process(self) -> dict:
        """
        Run the full pipeline and return the JSON-ready output record.
        """
        protonator = self._make_protonator()
        while True:
            retry = self._run_ph_grid(protonator)
            if retry is None:
                break
            protonator = retry

        recovered_record = self._recover_or_fill_states(protonator.engine_name)
        if recovered_record is not None:
            return recovered_record

        if not self.state_cache:
            return make_output_record(
                self.comp, "error", "no_valid_forms_after_fallback",
                states=[], ph_map=make_none_ph_map(self.pH_grid),
                engine=protonator.engine_name,
            )

        return build_state_records(self, protonator.engine_name)

    
    # RDKIT GEOMETRY (PyMOL fallback)

    def _build_rdkit_geometry_entries(
        self,
        molH: Chem.Mol,
        hidx_to_name: Dict[int, Tuple[str, str]],
    ) -> List[dict]:
        """Build geometry entries using only RDKit (no PyMOL required)."""
        conf = molH.GetConformer(0)
        entries: List[dict] = []

        for h_idx, (h_name, name_source) in hidx_to_name.items():
            h_atom = molH.GetAtomWithIdx(h_idx)
            neigh = [n for n in h_atom.GetNeighbors() if n.GetAtomicNum() != 1]
            if not neigh:
                continue
            neigh.sort(key=atom_priority)

            a_idx = neigh[0].GetIdx()
            A = molH.GetAtomWithIdx(a_idx)
            if not A.HasProp("ccd_name"):
                raise RuntimeError("Missing ccd_name on bonded atom")
            bonded_atom = normalize_ccd_atom_name(A.GetProp("ccd_name"))

            base_entry = {
                "h_name": h_name,
                "name_source": name_source,
                "bonded_atom": bonded_atom,
                "bond_length": bond_length_angstrom(conf, h_idx, a_idx),
                "angle_ref_atom": None,
                "dihedral_ref_atom": None,
                "bond_angle_deg": None,
                "dihedral_deg": None,
                "dihedral_defined": False,
            }

            b_atoms = [
                n for n in A.GetNeighbors() if n.GetAtomicNum() != 1
            ]
            b_atoms.sort(key=atom_priority)
            if not b_atoms:
                entries.append(base_entry)
                continue

            b_candidates: List[Tuple[str, int]] = []
            for b_atom in b_atoms:
                if not b_atom.HasProp("ccd_name"):
                    raise RuntimeError("Missing ccd_name on angle ref")
                b_candidates.append(
                    (
                        normalize_ccd_atom_name(b_atom.GetProp("ccd_name")),
                        b_atom.GetIdx(),
                    )
                )

            def c_candidate_groups_for_b(
                _b_name: str,
                b_idx: int,
            ) -> Tuple[List[Tuple[str, Chem.Atom]], List[Tuple[str, Chem.Atom]]]:
                b_atom = molH.GetAtomWithIdx(b_idx)
                primary_c_atoms = [
                    n for n in b_atoms if n.GetIdx() != b_idx
                ]
                primary_c_atoms.sort(key=atom_priority)
                fallback_c_atoms = [
                    n for n in b_atom.GetNeighbors()
                    if n.GetAtomicNum() != 1 and n.GetIdx() != a_idx
                ]
                primary_c_candidates = []
                for c_atom in primary_c_atoms:
                    if not c_atom.HasProp("ccd_name"):
                        raise RuntimeError("Missing ccd_name on dihedral ref")
                    primary_c_candidates.append(
                        (
                            normalize_ccd_atom_name(c_atom.GetProp("ccd_name")),
                            c_atom,
                        )
                    )
                fallback_c_candidates = []
                for c_atom in fallback_c_atoms:
                    if not c_atom.HasProp("ccd_name"):
                        raise RuntimeError("Missing ccd_name on dihedral ref")
                    fallback_c_candidates.append(
                        (
                            normalize_ccd_atom_name(c_atom.GetProp("ccd_name")),
                            c_atom,
                        )
                    )
                return primary_c_candidates, fallback_c_candidates

            def measure_angle_for_b(b_idx: int) -> Optional[float]:
                try:
                    return angle_deg(conf, h_idx, a_idx, b_idx)
                except Exception:
                    return None

            def measure_dihedral_for_bc(b_idx: int, c_atom: Chem.Atom) -> Optional[float]:
                try:
                    return dihedral_deg(conf, h_idx, a_idx, b_idx, c_atom.GetIdx())
                except Exception:
                    return None

            entries.append(
                select_best_h_geometry_entry(
                    base_entry=base_entry,
                    b_candidates=b_candidates,
                    c_candidate_groups_for_b=c_candidate_groups_for_b,
                    measure_angle=measure_angle_for_b,
                    measure_dihedral=measure_dihedral_for_bc,
                )
            )

        return entries
