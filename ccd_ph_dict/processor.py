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
    5. Retry or recover when needed: overlay fallback to plain pKasso,
    nearest-neighbor pH-gap propagation, or fixed CCD direct-geometry fallback
    if no valid pH-aware states are found.
    6. Build final per-state records by assigning CCD-style hydrogen names,
    measuring hydrogen geometry with RDKit, and collecting charge annotations.
    7. Return the complete JSON-ready output record.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from math import dist
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdCIPLabeler
from rdkit.Geometry import Point3D

from .atom_mapping import (
    CCDStereoMappingError,
    apply_ccd_double_bond_stereo,
    ccd_all_atom_ids,
    map_to_ccd_template,
)
from .constants import DeviationCode, INFORMATIONAL_DEVIATION_CODES, ProtonationSource
from .geometry import (
    build_ccd_heavy_to_hnames,
    embed_single_conformer,
    tetrahedral_coordinate_conflicts,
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
    scan_with_pkasso,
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
    def __init__(self, next_protonator: "BaseProtonator", message: str) -> None:
        super().__init__(message)
        self.next_protonator = next_protonator


class BaseProtonator: # template for the protonators
    engine_name: str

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


class PKassoProtonator(BaseProtonator):
    engine_name = "pkasso"

    def prepare(self, processor: "CompoundProcessor") -> None:
        if processor.pkasso_scan is None:
            processor.pkasso_scan = self._scan_frame(processor)

    def _scan_frame(
        self, processor: "CompoundProcessor"
    ) -> tuple[dict[float, ProtonatedState], dict[str, str], bool]:
        states: dict[float, ProtonatedState] = {}
        warnings: dict[str, str] = {}
        stereo_rejected = False
        template = processor._with_template_coordinates(processor.ccd_template_noH)
        if template is None:
            warnings[DeviationCode.PKASSO_RECONSTRUCTION_FAILED] = (
                "No complete, stereochemically compatible CCD coordinate template is available"
            )
            return states, warnings, stereo_rejected

        mapped_states: Dict[str, Optional[ProtonatedState]] = {}

        def report_warning(message: str) -> None:
            warnings.setdefault(DeviationCode.PKASSO_PREDICTION_WARNING, message)

        try:
            skipped = apply_ccd_double_bond_stereo(template, processor.comp)
            Chem.AssignStereochemistryFrom3D(template, replaceExistingTags=False)
            unresolved = {tuple(sorted(site)): reason for site, reason in skipped.items()}
            for site, label in processor._ccd_cip_labels(template).items():
                declared = processor.ccd_stereo[site]
                if label != declared:
                    unresolved.setdefault(site, f"CCD declares {declared}, input gives {label}")
            if unresolved:
                warnings[DeviationCode.CCD_STEREO_UNRESOLVED] = (
                    "Unresolved CCD stereo at "
                    + ", ".join(f"{'–'.join(site)} ({reason})" for site, reason in unresolved.items())
                )
            processor.visual_debug.smiles(
                "pkasso_input_canonical_smiles",
                Chem.MolToSmiles(template),
                mol=template,
                extra={
                    "source": ProtonationSource.PKASSO,
                    "stage": "pkasso_input_template",
                    "coordinate_source": processor.template_coord_source,
                },
            )
            for pH, smiles, predicted in scan_with_pkasso(template, processor.pH_grid, report_warning):
                if smiles not in mapped_states:
                    try:
                        mapped_states[smiles] = self._map_state(predicted, template, smiles, warnings)
                    except (ValueError, RuntimeError) as exc:
                        stereo_rejected |= isinstance(exc, CCDStereoMappingError)
                        mapped_states[smiles] = None
                        warnings.setdefault(DeviationCode.PKASSO_RECONSTRUCTION_FAILED, f"{smiles}: {exc}")
                state = mapped_states[smiles]
                if state is not None:
                    states[pH] = state
        except Exception as exc:
            states.clear()
            warnings[DeviationCode.PKASSO_PREDICTION_FAILED] = f"pKasso scan failed ({type(exc).__name__}): {exc}"
            processor.logger.debug("%s: pKasso scan raised an exception", processor.comp.ccd_id, exc_info=True)
        return states, warnings, stereo_rejected

    @staticmethod
    def _map_state(
        predicted: Chem.Mol, template: Chem.Mol, smiles: str, warnings: dict[str, str]
    ) -> ProtonatedState:
        # Keep bond orders, aromaticity, and explicit H atoms that define stereo.
        stripped = Chem.RemoveHs(predicted, sanitize=False)
        stripped.UpdatePropertyCache()
        mol, ambiguous, search_limit_reached = map_to_ccd_template(stripped, template)
        if ambiguous:
            warnings.setdefault(
                DeviationCode.PKASSO_ATOM_MAPPING_AMBIGUITY,
                "Equally scored mappings change atom or bond chemistry at CCD labels. "
                "Using a deterministic assignment",
            )
        if search_limit_reached:
            warnings.setdefault(
                DeviationCode.PKASSO_ATOM_MAPPING_SEARCH_LIMIT,
                "The CCD atom mapping search reached its candidate limit. "
                "Using the best assignment found",
            )
        return ProtonatedState(mol, smiles, ProtonationSource.PKASSO)

    def protonate(
        self,
        processor: "CompoundProcessor",
        pH: float,
    ) -> Optional[ProtonatedState]:
        assert processor.pkasso_scan is not None
        state = processor.pkasso_scan[0].get(pH)
        if state is not None and processor.visual_debug.enabled:
            processor.visual_debug.smiles(
                "pkasso_canonical_smiles",
                state.smiles,
                pH=pH,
                mol=state.mol,
                extra={"pH": f"{pH:.1f}", "source": state.source_tag},
            )
        return state


class PKassoWithNucleobaseOverlayProtonator(PKassoProtonator):
    engine_name = "pkasso_with_nucleobase_overlay"

    def __init__(self, base_id: str) -> None:
        self.base_id = base_id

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
        if (
            not overlay_state.ok
            or overlay_state.mol_noH is None
            or overlay_state.canonical_smiles is None
        ):
            error_kind = overlay_state.error_kind or "nucleobase_overlay_incomplete_output"
            raise ProtonatorRetry(
                PKassoProtonator(),
                f"Nucleobase overlay for {self.base_id} failed at pH {pH:.1f} "
                f"({error_kind}). Retrying with plain pKasso",
            )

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
        self.ccd_stereo = {
            (name,): atom.stereo_config
            for name, atom in comp.atoms.items()
            if atom.stereo_config in {"R", "S"}
        }
        self.ccd_stereo.update({
            tuple(sorted((bond.atom_id_1, bond.atom_id_2))): bond.stereo_config
            for bond in comp.bonds if bond.stereo_config in {"E", "Z"}
        })
        self.forbidden_ids = ccd_all_atom_ids(comp)
        self.ccd_heavy_to_hnames = build_ccd_heavy_to_hnames(mol_ccd)
        self.ccd_model_atom_xyz, self.ccd_ideal_atom_xyz = self._build_ccd_atom_xyz()
        # State tracking across the pH loop.
        self.pkasso_scan: Optional[tuple[dict[float, ProtonatedState], dict[str, str], bool]] = None
        self.state_cache: Dict[str, Chem.Mol] = {}
        self.state_smiles: Dict[str, str] = {}
        self.pick_cache: Dict[str, Optional[ConformerPick]] = {}
        self.template_heavy_xyz: Optional[Dict[str, Tuple[float, float, float]]] = None
        self.template_coord_source = "unknown"
        self.ph_map: Dict[str, str] = {}
        self.discovered_states: Dict[str, Set[float]] = {}
        self._visual_debug_final_state_id_by_state_id: Dict[str, str] = {}
        self.omitted_h_counts: Dict[str, int] = {}

        self._setup_geometry_template()
    
    def _warn_deviation(self, code: str, message: str) -> None:
        """
        Emit a structured diagnostic for a normal-path deviation.
        When a worker-level callback is provided, deduplication and formatting
        are handled there.
        """
        if self._deviation_warn is not None:
            self._deviation_warn(code, message)
        else:
            level = logging.INFO if code in INFORMATIONAL_DEVIATION_CODES else logging.WARNING
            self.logger.log(level, "%s: %s", self.comp.ccd_id, message)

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
            {
                normalize_ccd_atom_name(atom_id): normalize_element_symbol(atom.element)
                for atom_id, atom in self.comp.atoms.items()
            },
            {"source": source},
        )

    def _complete_ccd_heavy_xyz(
        self, atom_xyz: dict[str, tuple[float, float, float]]
    ) -> Optional[dict[str, tuple[float, float, float]]]:
        required_names = [
            normalize_ccd_atom_name(atom.GetProp("ccd_name"))
            for atom in self.ccd_template_noH.GetAtoms()
            if atom.GetAtomicNum() != 1 and atom.HasProp("ccd_name")
        ]
        if required_names and all(name in atom_xyz for name in required_names):
            return {name: atom_xyz[name] for name in required_names}
        return None

    def _ccd_frame_labels(
        self, atom_xyz: dict[str, tuple[float, float, float]],
    ) -> dict[tuple[str, ...], str]:
        # Use the original CCD chemistry, before protonation changes CIP priorities.
        original = self.mol_ccd
        if any(atom.GetProp("ccd_name") not in atom_xyz for atom in original.GetAtoms()):
            original = self.ccd_template_noH
        mol = Chem.Mol(original)
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.Set3D(True)
        for atom in mol.GetAtoms():
            xyz = atom_xyz.get(atom.GetProp("ccd_name"))
            if xyz is None:
                return {}
            conf.SetAtomPosition(atom.GetIdx(), Point3D(*xyz))
        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=True)
        Chem.AssignAtomChiralTagsFromStructure(mol)
        if any(len(site) == 2 for site in self.ccd_stereo):
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=False)
        return self._ccd_cip_labels(mol)

    def _ccd_cip_labels(self, mol: Chem.Mol) -> dict[tuple[str, ...], str]:
        if not self.ccd_stereo:
            return {}
        by_name = {
            atom.GetProp("ccd_name"): atom
            for atom in mol.GetAtoms() if atom.HasProp("ccd_name")
        }
        atoms, bonds = {}, {}
        for site in self.ccd_stereo:
            if not all(name in by_name for name in site):
                continue
            if len(site) == 1:
                atoms[site] = by_name[site[0]]
            else:
                bond = mol.GetBondBetweenAtoms(*(by_name[name].GetIdx() for name in site))
                if bond is not None:
                    bonds[site] = bond

        for item in (atoms | bonds).values():
            item.ClearProp("_CIPCode")
        rdCIPLabeler.AssignCIPLabels(
            mol,
            atomsToLabel=[atom.GetIdx() for atom in atoms.values()],
            bondsToLabel=[bond.GetIdx() for bond in bonds.values()],
        )
        labels = {
            site: item.GetProp("_CIPCode")
            for site, item in (atoms | bonds).items() if item.HasProp("_CIPCode")
        }
        return {
            site: label.upper() for site, label in labels.items()
            if label in {"R", "S"} or label.upper() in {"E", "Z"}
        }

    def _mapped_ccd_descriptors(self) -> Iterator[tuple[Chem.Mol, dict[tuple[str, ...], str]]]:
        graph = Chem.MolToSmiles(self.ccd_template_noH, isomericSmiles=False)
        for smiles in self.comp.canonical_smiles:
            descriptor = Chem.MolFromSmiles(smiles)
            if descriptor is None or Chem.MolToSmiles(descriptor, isomericSmiles=False) != graph:
                continue
            try:
                mapped, ambiguous, limited = map_to_ccd_template(descriptor, self.ccd_template_noH)
            except (ValueError, RuntimeError):
                continue
            if not ambiguous and not limited:
                yield mapped, self._ccd_cip_labels(mapped)

    def _validated_ccd_frame(
        self, atom_xyz: dict[str, tuple[float, float, float]], kind: str,
    ) -> Optional[dict[str, tuple[float, float, float]]]:
        heavy_xyz = self._complete_ccd_heavy_xyz(atom_xyz)
        if heavy_xyz is None or (self.route is not None and not self.route.requires_pkasso):
            return heavy_xyz
        if not self.ccd_stereo:
            return heavy_xyz

        labels = self._ccd_frame_labels(atom_xyz)
        conflicts = {site: self.ccd_stereo[site] for site in labels if labels[site] != self.ccd_stereo[site]}
        if not conflicts:
            return heavy_xyz

        other_xyz = self.ccd_model_atom_xyz if kind == "ideal" else self.ccd_ideal_atom_xyz
        other_labels = {}
        if self._complete_ccd_heavy_xyz(other_xyz) is not None:
            other_labels = self._ccd_frame_labels(other_xyz)

        corroborated = [site for site, label in conflicts.items() if other_labels.get(site) == label]
        if not corroborated:
            # Descriptors that leave a site unspecified contribute no vote.
            descriptors = [labels for _, labels in self._mapped_ccd_descriptors()]
            corroborated = [
                site for site, label in conflicts.items()
                if {entry[site] for entry in descriptors if site in entry} == {label}
            ]
        if corroborated:
            self.logger.info(
                "%s: CCD %s coordinates disagree with corroborated stereo at %s",
                self.comp.ccd_id, kind, ", ".join("–".join(site) for site in sorted(corroborated)),
            )
            return None
        return heavy_xyz

    def _setup_geometry_template(self) -> None:
        """
        Establish a set of heavy-atom 3-D coordinates to be reused across all
        protonation states (avoids re-running ETKDG for every state).
        Preference order:
        1. CCD ideal/model coordinates.
        2. ETKDG conformer from the template molecule.
        """
        for atom_xyz, kind in (
            (self.ccd_ideal_atom_xyz, "ideal"),
            (self.ccd_model_atom_xyz, "model"),
        ):
            heavy_xyz = self._validated_ccd_frame(atom_xyz, kind)
            if heavy_xyz is not None:
                self._use_ccd_geometry_template(heavy_xyz, kind)
                return

        template = self.ccd_template_noH
        if self.route is not None and self.route.requires_pkasso:
            # Outside the stereo conflict path pKasso still needs a CCD frame.
            if not any(self._complete_ccd_heavy_xyz(xyz) for xyz in (
                self.ccd_ideal_atom_xyz, self.ccd_model_atom_xyz,
            )):
                return
            # Generate a replacement frame only from a descriptor that
            # supplies every declared configuration.
            template = next(
                (mol for mol, labels in self._mapped_ccd_descriptors() if labels == self.ccd_stereo),
                None,
            )
            if template is None:
                self._warn_deviation(
                    DeviationCode.CCD_STEREO_UNRESOLVED,
                    "CCD frames conflict with corroborated stereo and no descriptor confirms all declarations",
                )
                return

        from_descriptor = template is not self.ccd_template_noH
        template_pick = embed_single_conformer(template, seed=self.seed)
        if template_pick is None:
            self._warn_deviation(
                DeviationCode.RDKIT_ETKDG_TEMPLATE_FAILED,
                "CCD coordinate template was unavailable and RDKit ETKDG could not generate a reusable geometry template from the original CCD topology",
            )
            return

        conformer = template_pick.molH.GetConformer()
        xyz_map = {
            atom.GetProp("ccd_name"): tuple(conformer.GetAtomPosition(atom.GetIdx()))
            for atom in template_pick.molH.GetAtoms()
            if atom.GetAtomicNum() != 1 and atom.HasProp("ccd_name")
        }
        if from_descriptor and self._ccd_frame_labels(xyz_map) != self.ccd_stereo:
            self._warn_deviation(
                DeviationCode.RDKIT_ETKDG_TEMPLATE_FAILED,
                "The RDKit ETKDG template did not reproduce the corroborated CCD stereo",
            )
            return

        self.template_heavy_xyz = xyz_map
        self.template_coord_source = "rdkit_etkdg"
        message = "Using a reusable RDKit ETKDG geometry template"
        if from_descriptor:
            message += " from a stereo-compatible CCD descriptor"
        self._warn_deviation(DeviationCode.RDKIT_ETKDG_GEOMETRY_FALLBACK, message)
        self.visual_debug.template_xyz(
            "geometry_template_rdkit_etkdg",
            xyz_map,
            {
                normalize_ccd_atom_name(atom_id): normalize_element_symbol(atom.element)
                for atom_id, atom in self.comp.atoms.items()
            },
            {"source": "RDKit ETKDG fallback", "seed": self.seed, "method": template_pick.method},
        )

    # CONFORMER MANAGEMENT

    def _with_template_coordinates(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        if self.template_heavy_xyz is None:
            return None
        seeded = Chem.Mol(mol)
        conf = Chem.Conformer(seeded.GetNumAtoms())
        conf.Set3D(True)
        ccd_xyz = {
            "ccd_ideal": self.ccd_ideal_atom_xyz,
            "ccd_model": self.ccd_model_atom_xyz,
        }.get(self.template_coord_source, {})
        for atom in seeded.GetAtoms():
            if atom.GetAtomicNum() == 1:
                # The mapper retains only terminal P/S stereochemical hydrogens.
                if atom.GetDegree() != 1:
                    return None
                parent = atom.GetNeighbors()[0]
                if not parent.HasProp("ccd_name") or parent.GetTotalNumHs(includeNeighbors=True) != 1:
                    return None
                parent_name = normalize_ccd_atom_name(parent.GetProp("ccd_name"))
                h_names = self.ccd_heavy_to_hnames.get(parent_name, [])
                if len(h_names) != 1:
                    return None
                xyz = ccd_xyz.get(h_names[0])
                parent_xyz = self.template_heavy_xyz.get(parent_name)
                if xyz is None or parent_xyz is None or not 0.7 <= dist(xyz, parent_xyz) <= 1.8:
                    return None
            else:
                if not atom.HasProp("ccd_name"):
                    return None
                name = normalize_ccd_atom_name(atom.GetProp("ccd_name"))
                xyz = self.template_heavy_xyz.get(name)
                if xyz is None:
                    return None
            conf.SetAtomPosition(atom.GetIdx(), Point3D(*xyz))
        seeded.RemoveAllConformers()
        seeded.AddConformer(conf, assignId=True)
        return seeded

    def _build_conformer_pick(self, mol: Chem.Mol) -> Optional[ConformerPick]:
        """Place hydrogens with the original CCD heavy-atom positions held fixed."""
        try:
            seeded = self._with_template_coordinates(mol)
            if seeded is None:
                return None
            molH = Chem.AddHs(seeded, addCoords=True)
            conflicts = tetrahedral_coordinate_conflicts(molH)
        except Exception:
            return None
        if conflicts:
            self.logger.debug(
                "%s: hydrogen placement disagrees with state stereochemistry at %s",
                self.comp.ccd_id, ", ".join(conflicts),
            )
            return None
        method = (
            "rdkit_template_transfer"
            if self.template_coord_source == "rdkit_etkdg"
            else "ccd_template_transfer"
        )
        return ConformerPick(molH=molH, method=method, seed=self.seed)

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

    # STATE TRACKING

    def _reset_state_tracking(self) -> None:  # Important for re-tries
        """Clear all per-run protonation-state caches before a retry."""
        self.state_cache.clear()
        self.state_smiles.clear()
        self.pick_cache.clear()
        self.ph_map.clear()
        self.discovered_states.clear()
        self._visual_debug_final_state_id_by_state_id.clear()
        self.omitted_h_counts.clear()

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
            return PKassoWithNucleobaseOverlayProtonator(self.route.overlay_base)
        return PKassoProtonator()

    def _usable_states(
        self, protonator: BaseProtonator, warnings: dict[str, str],
    ) -> dict[float, tuple[str, ProtonatedState, ConformerPick]]:
        # Resolve the full grid first. An overlay retry can then reuse the
        # predictions without rebuilding 3D states from the abandoned attempt.
        candidates: Dict[str, Tuple[ProtonatedState, List[float]]] = {}
        for pH in self.pH_grid:
            state = protonator.protonate(self, pH)
            if state is None:
                self.logger.debug("%s pH=%.1f: protonation failed", self.comp.ccd_id, pH)
                continue

            state = protonator.after_name_mapping(self, state, pH)
            state_id = state_id_from_smiles(state.smiles)
            candidates.setdefault(state_id, (state, []))[1].append(pH)

        usable = {}
        for state_id, (state, ph_values) in candidates.items():
            pick = self._build_conformer_pick(state.mol)
            if pick is None:
                if isinstance(protonator, PKassoProtonator):
                    warnings.setdefault(
                        DeviationCode.PKASSO_RECONSTRUCTION_FAILED,
                        f"3D conformer reconstruction failed for {state.smiles}",
                    )
                self.visual_debug.note(
                    "state_conformer_build_failed",
                    "3D conformer reconstruction failed for this state.",
                    {"pH_values": ph_values, "source": state.source_tag, "smiles": state.smiles},
                )
                continue
            for pH in ph_values:
                usable[pH] = (state_id, state, pick)
        return usable

    def _try_model_frame(
        self,
        protonator: PKassoProtonator,
        ideal_states: dict[float, tuple[str, ProtonatedState, ConformerPick]],
        warnings: dict[str, str],
    ) -> dict[float, tuple[str, ProtonatedState, ConformerPick]]:
        model_xyz = self._validated_ccd_frame(self.ccd_model_atom_xyz, "model")
        if model_xyz is None:
            return ideal_states

        ideal_xyz, ideal_scan = self.template_heavy_xyz, self.pkasso_scan
        self._use_ccd_geometry_template(model_xyz, "model")
        self.pkasso_scan = protonator._scan_frame(self)
        model_warnings = self.pkasso_scan[1].copy()
        try:
            model_states = self._usable_states(protonator, model_warnings)
        except ProtonatorRetry as retry:
            self.logger.debug("%s: model frame overlay failed (%s)", self.comp.ccd_id, retry)
            model_states = {}

        # Compare the final chemistry with CCD atom identities encoded as maps.
        # Canonical SMILES alone would treat some label swaps as identical.
        def labelled_smiles(state: ProtonatedState) -> str:
            mol = Chem.Mol(state.mol)
            for atom in mol.GetAtoms():
                if atom.HasProp("ccd_name"):
                    atom.SetAtomMapNum(atom.GetIdx() + 1)
            return Chem.MolToSmiles(mol)

        if ideal_states.keys() < model_states.keys() and all(
            labelled_smiles(state) == labelled_smiles(model_states[ph][1])
            for ph, (_, state, _) in ideal_states.items()
        ):
            warnings.clear()
            warnings.update(model_warnings)
            self.logger.info("%s: recovered pH states using the CCD model frame", self.comp.ccd_id)
            return model_states

        self.template_heavy_xyz = ideal_xyz
        self.template_coord_source = "ccd_ideal"
        self.pkasso_scan = ideal_scan
        self.logger.debug("%s: retaining the ideal CCD frame after model trial", self.comp.ccd_id)
        return ideal_states

    def _run_ph_grid(self, protonator: BaseProtonator) -> Optional[BaseProtonator]:
        self._reset_state_tracking()
        protonator.prepare(self)
        warnings = self.pkasso_scan[1].copy() if self.pkasso_scan is not None else {}
        try:
            states = self._usable_states(protonator, warnings)
        except ProtonatorRetry as retry:
            code = DeviationCode.NUCLEOBASE_OVERLAY_FALLBACK_TO_PKASSO
            self._warn_deviation(code, str(retry))
            self.visual_debug.note(code, str(retry), {})
            return retry.next_protonator

        if (
            isinstance(protonator, PKassoProtonator)
            and self.pkasso_scan is not None and self.pkasso_scan[2]
            and self.template_coord_source == "ccd_ideal"
        ):
            states = self._try_model_frame(protonator, states, warnings)

        for code, message in warnings.items():
            self._warn_deviation(code, message)
            self.visual_debug.note(code, message, {})

        for pH in self.pH_grid:
            key = f"{pH:.1f}"
            if pH not in states:
                self.ph_map[key] = "none"
                continue
            state_id, state, pick = states[pH]
            self.ph_map[key] = state_id
            if state_id in self.discovered_states:
                self.discovered_states[state_id].add(pH)
                continue

            donors_ccd, acceptors_ccd = compute_hbond_donors_acceptors_ccd(
                state.mol, self.logger, deviation_warn=self._warn_deviation
            )
            state.mol.SetProp("_hbond_donor_names", json.dumps(donors_ccd))
            state.mol.SetProp("_hbond_acceptor_names", json.dumps(acceptors_ccd))
            state.mol.SetProp("_ph_aware", "true")
            state.mol.SetProp("_protonation_source", state.source_tag)

            self.logger.debug(
                "%s: New state at pH=%.1f: %s (charge=%d)",
                self.comp.ccd_id, pH, state.smiles, Chem.GetFormalCharge(state.mol),
            )
            self.discovered_states[state_id] = {pH}
            self.state_cache[state_id] = state.mol
            self.state_smiles[state_id] = state.smiles
            self.pick_cache[state_id] = pick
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
