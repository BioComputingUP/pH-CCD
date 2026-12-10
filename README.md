# pH-CCD: a pH-aware extension of the Chemical Component Dictionary

This repository builds a pH-aware hydrogen dictionary from the Protein Data Bank Chemical Component Dictionary (CCD). The result is a compact SQLite database that can be queried by CCD compound ID and pH.

## How the two scripts work

1. `generate_json_from_ccd.py` reads a CCD file in mmCIF format and writes one JSON file per processed compound. For most compounds, pKasso with the MolGpKa model selects the predominant protonation state at each sampled pH. Standard amino acids and nucleotides use built-in pKa rules, and some compounds use one fixed CCD state across the full range. The default grid runs from pH 0.0 to 14.0 in steps of 0.5. Each state records hydrogen geometry, hydrogen-bond donors and acceptors, and an `atom_formal_charges` map from CCD heavy-atom names to signed integers or `null` for unknown charges.
2. `json_to_sql.py` collects those JSON files into one SQLite database. Consecutive grid points with the same state are stored as a single pH range. Each range stores its SMILES, hydrogen geometry, and atom roles together in one BLOB compressed with a shared zlib dictionary.

For pH-dependent states, RDKit builds hydrogen geometry using a shared heavy-atom template. The script prefers complete CCD ideal coordinates, then complete model coordinates, and can fall back to an RDKit ETKDG template when both CCD frames are incomplete. States are mapped back to CCD atom names with stereochemistry checks.

## Downloading the CCD

Download the **mmCIF** file (`components.cif.gz`) and decompress it. [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd)

## Running the scripts

Run the commands from the repository directory in a Python environment with Gemmi, RDKit, and pKasso with its MolGpKa backend. OpenBabel is optional and is preferred for hydrogen-bond annotation on the RDKit path. PyMOL is optional and supplies geometry and hydrogen-bond annotations for fixed CCD states.

Generate JSON files from `components.cif` and save a detailed report.

```bash
python generate_json_from_ccd.py --ccd components.cif --outdir results --verbose
```

Use `--ph-step 0.1` to change the grid spacing, `--jobs 4` to use four worker processes, or `--ids ATP BEN` to process just those CCD IDs. Run `python generate_json_from_ccd.py --help` for all options.

Review the generation report, then convert the JSON files into a new database. The converter reads `state_data.zdict` from the repository and embeds it in the database.

```bash
python json_to_sql.py --input-dir results --output db/ph-ccd-v1.db
```

Files with no usable states contribute no rows. The converter stages the database and publishes it at the output path only after a successful build.

## Reading the reports

The first script prints a summary at the end of the run. With `--verbose`, it saves the summary and detailed processing messages under `reports/` as `ccd_ph_dict_run_YYYYMMDD_HHMMSS.txt`.

- **Cleanly OK** compounds completed without a recorded fallback or warning and are grouped by processing route.
- **OK with fallbacks** compounds completed using a fallback.
- **OK with warnings only** compounds completed with a diagnostic warning and no fallback.
- **Skipped** and **Errors** list compounds that produced no usable result. The report also shows the most common reasons.
- **Diagnostic annotations** list affected CCD IDs by fallback or warning type, including pKasso scan timeouts, unresolved stereochemistry, and pH gaps filled from nearby states. A compound can appear in more than one group.

After conversion, the second script reports the number of compounds and state/pH-range rows, the total compressed payload size, and the database file size.

## Querying the database

These examples use the database built above. It has `PRAGMA user_version = 1`, with pH ranges and payloads in `state_lookup` and the shared compression dictionary in `blob_dictionary`.

Query `state_lookup` with a CCD ID and a pH value from the grid used to build the database.

```sql
SELECT state_data
FROM state_lookup
WHERE compound_id = ? AND ? BETWEEN ph_min AND ph_max
LIMIT 1;
```

Python can read and decode the payload with the standard library.

```python
import json
import sqlite3
import zlib

with sqlite3.connect("file:db/ph-ccd-v1.db?mode=ro", uri=True) as db:
    row = db.execute("""
        SELECT state_data
        FROM state_lookup
        WHERE compound_id = ? AND ? BETWEEN ph_min AND ph_max
        LIMIT 1
    """, ("ATP", 7.0)).fetchone()
    dictionary = db.execute(
        "SELECT dictionary FROM blob_dictionary WHERE id = 1"
    ).fetchone()[0]

if row is not None:
    decoder = zlib.decompressobj(zdict=dictionary)
    smiles, hydrogens, atom_roles = json.loads(decoder.decompress(row[0]))
    if "O2A" in atom_roles:
        role_mask, formal_charge = atom_roles["O2A"]
        print("O2A", formal_charge, "acceptor" if role_mask & 2 else "")
```

The decoded payload is `[smiles, h_geom, atom_roles]`. SMILES may be `null` for fixed CCD states. Each hydrogen entry is `[name, bonded_atom, bond_length, bond_angle, angle_reference, dihedral, dihedral_reference]`, with lengths in ångströms and angles in degrees. Some geometry values may be `null`.

Atom roles are stored as `{atom_name: [role_mask, formal_charge]}`, where bits `1`, `2`, `4`, and `8` mean donor, acceptor, cationic, and anionic, respectively. The charge is a signed integer or `null` if unknown. Only atoms with at least one role bit are included. An empty query result means the database has no range covering that compound and pH.
