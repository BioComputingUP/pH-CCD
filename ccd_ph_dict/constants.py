"""
This module holds every hard-coded value, table, and set that the rest of
the code references.
"""

from __future__ import annotations
from typing import Dict, Set, Tuple
from rdkit.Chem.rdchem import BondType

# STRUCTURED STATUS / DIAGNOSTIC CODES

class DeviationCode:
    CCD_FALLBACK_NO_PROTONATION_STATES = "ccd_fallback_no_protonation_states"
    CCD_STEREO_UNRESOLVED = "ccd_stereo_unresolved"
    PKASSO_PREDICTION_FAILED = "pkasso_prediction_failed"
    PKASSO_PREDICTION_WARNING = "pkasso_prediction_warning"
    PKASSO_RECONSTRUCTION_FAILED = "pkasso_reconstruction_failed"
    PKASSO_ATOM_MAPPING_AMBIGUITY = "pkasso_atom_mapping_ambiguity"
    PKASSO_ATOM_MAPPING_SEARCH_LIMIT = "pkasso_atom_mapping_search_limit"
    NUCLEOBASE_OVERLAY_FALLBACK_TO_PKASSO = "nucleobase_overlay_fallback_to_pkasso"
    OPENBABEL_HBOND_RDKIT_FALLBACK = "openbabel_hbond_rdkit_fallback"
    PH_GAP_STATE_PROPAGATION = "ph_gap_state_propagation"
    PARTIAL_H_GEOMETRY = "partial_h_geometry"
    UNRESOLVED_H_CLASH = "unresolved_h_clash"
    RDKIT_ETKDG_GEOMETRY_FALLBACK = "rdkit_etkdg_geometry_fallback"
    RDKIT_ETKDG_TEMPLATE_FAILED = "rdkit_etkdg_template_failed"
    SANITIZE_FAILED_FIXED_CCD_FALLBACK = "sanitize_failed_fixed_ccd_fallback"


INFORMATIONAL_DEVIATION_CODES = frozenset({DeviationCode.PKASSO_ATOM_MAPPING_AMBIGUITY})


class ProtonationSource:
    AMINO_ACID_PKA_MODEL = "amino_acid_pka_model"
    BIOPOLYMER_LIKE_NUCLEOBASE_OVERLAY = "nucleobase_overlay"
    CCD_ORIGINAL = "ccd_original"
    FIXED_CCD_DIRECT_GEOMETRY = "ccd_direct_geometry"
    PKASSO = "pkasso"
    NUCLEOTIDE_PKA_MODEL = "nucleotide_pka_model"


# RUNTIME DEFAULTS AND pH RANGE

DEFAULT_ETKDG_SEED = 2026
PH_MIN_FIXED = 0.0
PH_MAX_FIXED = 14.0

# Short nonbonded contacts involving a hydrogen, in the generated CCD frame.
H_H_CLASH_DISTANCE = 1.4  # Å
H_HEAVY_CLASH_RADIUS_FRACTION = 0.58
H_CLASH_MMFF_MAX_ITERATIONS = 300


# METALS / METALLOIDS (collected form atom symbols present in CCD, then classified)

METALS: Set[str] = {
    "AC", "AG", "AL", "AM", "AU", "BA", "BE", "BI", "CA", "CD", "CE", "CF", "CM", "CO", "CR", "CS", "CU", "DY", "ER",
    "EU", "FE", "GA", "GD", "HF", "HG", "HO", "IN", "IR", "K", "LA", "LI", "LU", "MG", "MN", "MO", "NA", "ND", "NI", 
    "OS", "PB", "PD", "PR", "PT", "PU", "RB", "RE", "RH", "RU", "SC", "SM", "SN", "SR", "TA", "TB", "TH", "TI", "TL", 
    "U", "V", "W", "Y", "YB", "ZN", "ZR",
}

METALLOIDS: Set[str] = {
    "AS", "B", "SB", "SI", "TE",
}

METAL_LIKE_ELEMENTS: Set[str] = METALS | METALLOIDS


# BOND ORDER MAPS

ORDER_MAP = {
    "SING": BondType.SINGLE,
    "DOUB": BondType.DOUBLE,
    "TRIP": BondType.TRIPLE,
    "QUAD": BondType.QUADRUPLE,
    "AROM": BondType.AROMATIC,
}
AROMATIC_ORDERS = {"AROM"}
DELOCALIZED_ORDERS = {"DELO"}
# Valid CCD values that do not have a corresponding RDKit covalent bond type.
UNSUPPORTED_CCD_BOND_ORDERS = {"PI", "POLY"}


# STANDARD AMINO ACID/NUCLEOTIDE RESIDUE SETS

STANDARD_AMINO_ACIDS: Set[str] = {
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
}
STANDARD_NUCLEOTIDES: Set[str] = {
    "A", "C", "G", "U",      # RNA
    "DA", "DC", "DG", "DT",  # DNA
}

# Compounds that try the nucleobase overlay.
# Structure matching gave poor results, so we use a curated list instead.
# The list is not exhaustive, it contains the ones we've noticed or know of.
NUCLEOBASE_ONLY_OVERLAY_BASE_BY_ID: Dict[str, str] = {
    # Adenine base, RNA-like
    "ADN": "A",   # ADENOSINE
    "AMP": "A",   # ADENOSINE MONOPHOSPHATE
    "2AM": "A",   # ADENOSINE-2'-MONOPHOSPHATE
    "ADP": "A",   # ADENOSINE-5'-DIPHOSPHATE
    "ATP": "A",   # ADENOSINE-5'-TRIPHOSPHATE
    "CMP": "A",   # ADENOSINE-3',5'-CYCLIC-MONOPHOSPHATE
    "A2P": "A",   # ADENOSINE-2',5'-DIPHOSPHATE
    "A3P": "A",   # ADENOSINE-3',5'-DIPHOSPHATE
    "A23": "A",   # ADENOSINE-5'-PHOSPHATE-2',3'-CYCLIC PHOSPHATE
    "PAP": "A",   # 3'-PHOSPHATE-ADENOSINE-5'-DIPHOSPHATE
    "ADX": "A",   # ADENOSINE-5'-PHOSPHOSULFATE
    "AQP": "A",   # ADENOSINE-5'-TETRAPHOSPHATE
    "APR": "A",   # ADENOSINE-5'-DIPHOSPHORIBOSE
    "APN": "A",   # 2-AMINOETHYLGLYCINE-CARBONYLMETHYLENE-ADENINE
    # Adenine base, DNA-like
    "D5M": "DA",  # 2'-DEOXYADENOSINE-5'-MONOPHOSPHATE
    "101": "DA",  # 2'-DEOXY-ADENOSINE 3'-MONOPHOSPHATE
    "AD2": "DA",  # 2'-DEOXYADENOSINE-3',5'-DIPHOSPHATE
    "DAT": "DA",  # 2'-DEOXYADENOSINE-5'-DIPHOSPHATE
    "DTP": "DA",  # 2'-DEOXYADENOSINE-5'-TRIPHOSPHATE
    # Guanine base, RNA-like
    "GMP": "G",   # GUANOSINE
    "2GP": "G",   # GUANOSINE-2'-MONOPHOSPHATE
    "3GP": "G",   # GUANOSINE-3'-MONOPHOSPHATE
    "5GP": "G",   # GUANOSINE-5'-MONOPHOSPHATE
    "GDP": "G",   # GUANOSINE-5'-DIPHOSPHATE
    "GTP": "G",   # GUANOSINE-5'-TRIPHOSPHATE
    "PGP": "G",   # GUANOSINE-3',5'-DIPHOSPHATE
    "PCG": "G",   # CYCLIC GUANOSINE MONOPHOSPHATE
    "23G": "G",   # GUANOSINE-5'-PHOSPHATE-2',3'-CYCLIC PHOSPHATE
    "GSP": "G",   # 5'-GUANOSINE-DIPHOSPHATE-MONOTHIOPHOSPHATE
    "G4P": "G",   # GUANOSINE-5',3'-TETRAPHOSPHATE
    "GPN": "G",   # 2-AMINOETHYLGLYCINE-CARBONYLMETHYLENE-GUANINE
    # Guanine base, DNA-like
    "DGP": "DG",  # 2'-DEOXYGUANOSINE-5'-MONOPHOSPHATE
    "DGI": "DG",  # 2'-DEOXYGUANOSINE-5'-DIPHOSPHATE
    "DGT": "DG",  # 2'-DEOXYGUANOSINE-5'-TRIPHOSPHATE
    "DDG": "DG",  # 2',3'-DIDEOXYGUANOSINE-5'-MONOPHOSPHATE
    "DG3": "DG",  # 2',3'-DIDEOXYGUANOSINE-5'-TRIPHOSPHATE
    # Cytosine base, RNA-like
    "CTN": "C",   # 4-AMINO-1-BETA-D-RIBOFURANOSYL-2(1H)-PYRIMIDINONE
    "C2P": "C",   # CYTIDINE-2'-MONOPHOSPHATE
    "C3P": "C",   # CYTIDINE-3'-MONOPHOSPHATE
    "C5P": "C",   # CYTIDINE-5'-MONOPHOSPHATE
    "CDP": "C",   # CYTIDINE-5'-DIPHOSPHATE
    "CTP": "C",   # CYTIDINE-5'-TRIPHOSPHATE
    "CC7": "C",   # 4-amino-1-[(2S,4aR,6R,7R,7aS)-2,7-dihydroxy-2-oxidotetrahydro-4H-furo[3,2-d][1,3,2]dioxaphosphinin-6-yl]pyrimidin-2(1H)-one
    "CPN": "C",   # 2-AMINOETHYLGLYCINE-CARBONYLMETHYLENE-CYTOSINE
    # Cytosine base, DNA-like
    "DCZ": "DC",  # 2'-DEOXYCYTIDINE
    "DCM": "DC",  # 2'-DEOXYCYTIDINE-5'-MONOPHOSPHATE
    "0AP": "DC",  # 2'-deoxycytidine 3',5'-bis(dihydrogen phosphate)
    "DCP": "DC",  # 2'-DEOXYCYTIDINE-5'-TRIPHOSPHATE
    "DOC": "DC",  # 2',3'-DIDEOXYCYTIDINE-5'-MONOPHOSPHATE
    "DCT": "DC",  # 2',3'-DIDEOXYCYTIDINE-5'-TRIPHOSPHATE
    # Uracil base, RNA-like
    "URI": "U",   # URIDINE
    "U2P": "U",   # PHOSPHORIC ACID MONO-[2-(2,4-DIOXO-3,4-DIHYDRO-2H-PYRIMIDIN-1-YL)-4-HYDROXY-5-HYDROXYMETHYL-TETRAHYDRO-FURAN-3-YL] ESTER
    "U3P": "U",   # 3'-URIDINEMONOPHOSPHATE
    "U5P": "U",   # URIDINE-5'-MONOPHOSPHATE
    "UDP": "U",   # URIDINE-5'-DIPHOSPHATE
    "UTP": "U",   # URIDINE-5'-TRIPHOSPHATE
    # Uracil base, DNA-like compounds still overlaid as uracil
    "DUR": "U",   # 2'-DEOXYURIDINE
    "DU":  "U",   # 2'-DEOXYURIDINE-5'-MONOPHOSPHATE
    "UMP": "U",   # 2'-DEOXYURIDINE-5'-MONOPHOSPHATE
    "DUD": "U",   # DEOXYURIDINE-5'-DIPHOSPHATE
    "DUT": "U",   # DEOXYURIDINE-5'-TRIPHOSPHATE
    # Thymine base, DNA-like
    "THM": "DT",  # THYMIDINE
    "TMP": "DT",  # THYMIDINE-5'-PHOSPHATE
    "TYD": "DT",  # THYMIDINE-5'-DIPHOSPHATE
    "TTP": "DT",  # THYMIDINE-5'-TRIPHOSPHATE
    "TPN": "DT",  # 2-AMINOETHYLGLYCINE-CARBONYLMETHYLENE-THYMINE
}

NUCLEOBASE_OVERLAY_HEAVY_ATOMS_BY_BASE: Dict[str, Set[str]] = {
    "A": {"N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"},
    "DA": {"N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"},
    "G": {"N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9"},
    "DG": {"N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9"},
    "C": {"N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"},
    "DC": {"N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"},
    "U": {"N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"},
    # Thymine's methyl carbon is intentionally excluded: it is not a protonatable site, 
    # and CCD compounds can name it inconsistently (C7 or C5M)
    "DT": {"N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"},
}

# TITRATABLE H TABLES 

# Amino-acid pKa table.
# From Pahari, S., Sun, L., & Alexov, E. (2019). PKAD: a database of
# experimentally measured pKa values of ionizable groups in proteins.
# Database, 2019. https://doi.org/10.1093/database/baz024
# And Haynes, W. M. (Ed.). (2017). CRC handbook of chemistry and physics:
# A ready-reference book of chemical and physical data (97th edition). CRC Press.
# - HXT is the backbone carboxyl proton.
# - H3 is the backbone amino proton.
AA_BACKBONE_H_PKA: Dict[str, float] = {"HXT": 3.16, "H3": 7.64}

AA_BACKBONE_H_PKA_BY_RESIDUE: Dict[str, Dict[str, float]] = {
    aa: dict(AA_BACKBONE_H_PKA)
    for aa in STANDARD_AMINO_ACIDS
}

AA_BASE_H_SITE: Dict[str, str] = {"H3": "N", "HXT": "OXT"}

AA_SIDECHAIN_H_PKA_BY_RESIDUE: Dict[str, Dict[str, float]] = {
    "ARG": {"HH22": 12.10},
    "ASP": {"HD2": 3.43},
    "CYS": {"HG": 6.25},
    "GLU": {"HE2": 4.14},
    "HIS": {"HD1": 6.45},
    "LYS": {"HZ3": 10.68},
    "TYR": {"HH": 10.98},
}

AA_SIDECHAIN_H_SITE_BY_RESIDUE: Dict[str, Dict[str, str]] = {
    "ASP": {"HD2": "OD2"},
    "GLU": {"HE2": "OE2"},
    "HIS": {"HD1": "ND1"},
    "CYS": {"HG": "SG"},
    "TYR": {"HH": "OH"},
    "LYS": {"HZ3": "NZ"},
    "ARG": {"HH22": "NH2"},
}

AA_TITRATABLE_H_PKA: Dict[str, Dict[str, float]] = {
    aa: {
        **AA_BACKBONE_H_PKA_BY_RESIDUE.get(aa, {}),
        **AA_SIDECHAIN_H_PKA_BY_RESIDUE.get(aa, {}),
    }
    for aa in STANDARD_AMINO_ACIDS
}

AA_TITRATABLE_H_SITE: Dict[str, Dict[str, str]] = {
    aa: {**AA_BASE_H_SITE, **AA_SIDECHAIN_H_SITE_BY_RESIDUE.get(aa, {})}
    for aa in STANDARD_AMINO_ACIDS
}

# Nucleotides pKa table.
# From Verdolino, V., Cammi, R., Munk, B. H., & Schlegel, H. B. (2008). 
# Calculation of p Ka Values of Nucleobases and the Guanine Oxidation Products 
# Guanidinohydantoin and Spiroiminodihydantoin using Density Functional 
# Theory and a Polarizable Continuum Model. The Journal of Physical Chemistry B, 
# 112(51), 16860–16873. https://doi.org/10.1021/jp8068877
# And Thaplyal, P., & Bevilacqua, P. C. (2014). Experimental Approaches for 
# Measuring pKa’s in RNA and DNA. In Methods in Enzymology (Vol. 549, pp. 189–219). 
# Elsevier. https://doi.org/10.1016/B978-0-12-801122-5.00009-X
NT_BASE_H_PKA: Dict[str, float] = {"HOP1": 0.0, "HOP2": 1.0, "HOP3": 6.5}
NT_BASE_H_SITE: Dict[str, str] = {"HOP1": "OP1", "HOP2": "OP2", "HOP3": "OP3"}

NT_RESIDUE_H_PKA: Dict[str, Dict[str, float]] = {
    "A":  {"HO2'": 13.0, "H1": 3.5},
    "C":  {"HO2'": 13.0, "H3": 4.2},
    "G":  {"HO2'": 13.0, "H1": 9.2, "H7": 1.6},
    "U":  {"HO2'": 13.0, "H3": 9.2},
    "DA": {"H1": 4.1},
    "DC": {"H3": 4.4},
    "DG": {"H1": 9.6, "H7": 3.3},
    "DT": {"H3": 9.9},
}

NT_RESIDUE_H_SITE: Dict[str, Dict[str, str]] = {
    "A":  {"HO2'": "O2'", "H1": "N1"},
    "C":  {"HO2'": "O2'", "H3": "N3"},
    "G":  {"HO2'": "O2'", "H1": "N1", "H7": "N7"},
    "U":  {"HO2'": "O2'", "H3": "N3"},
    "DA": {"H1": "N1"},
    "DC": {"H3": "N3"},
    "DG": {"H1": "N1", "H7": "N7"},
    "DT": {"H3": "N3"},
}

NT_TITRATABLE_H_PKA: Dict[str, Dict[str, float]] = {
    nt: {**NT_BASE_H_PKA, **NT_RESIDUE_H_PKA.get(nt, {})}
    for nt in STANDARD_NUCLEOTIDES
}

NT_TITRATABLE_H_SITE: Dict[str, Dict[str, str]] = {
    nt: {**NT_BASE_H_SITE, **NT_RESIDUE_H_SITE.get(nt, {})}
    for nt in STANDARD_NUCLEOTIDES
}
