"""
Convert pH-aware hydrogen JSON files to a SQLite lookup database.
"""

import argparse
import json
import logging
import os
import sqlite3
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# BLOB ENCODING

STATE_DICTIONARY_PATH = Path(__file__).with_name("state_data.zdict")
DATABASE_FORMAT_VERSION = 1
_DATABASE_PAGE_SIZE = 65536
_ZLIB_LEVEL = 9


def _hydrogen_geometry(h_list: List[dict]) -> List[list]:
    """Return one positional geometry list per hydrogen, with values rounded to four places."""
    rows = []
    for h in h_list:
        bond_length = h.get("bond_length")
        bond_angle = h.get("bond_angle_deg")
        dihedral = h.get("dihedral_deg")
        rows.append([
            h["h_name"],
            h["bonded_atom"],
            round(bond_length, 4) if bond_length is not None else None,
            round(bond_angle, 4) if bond_angle is not None else None,
            h["angle_ref_atom"],
            round(dihedral, 4) if dihedral is not None else None,
            h.get("dihedral_ref_atom"),
        ])
    return rows


def _atom_roles(
    donors: Set[str],
    acceptors: Set[str],
    atom_formal_charges: Dict[str, Optional[int]],
) -> Dict[str, Tuple[int, Optional[int]]]:
    """Return each role-bearing atom's role mask and formal charge."""
    if not isinstance(atom_formal_charges, dict):
        raise ValueError("atom_formal_charges must be a JSON object")
    for atom, charge in atom_formal_charges.items():
        if not isinstance(atom, str) or not atom.strip():
            raise ValueError("atom_formal_charges keys must be nonempty atom names")
        if charge is not None and type(charge) is not int:
            raise ValueError(f"formal charge for atom {atom!r} must be an integer or null")

    missing = (donors | acceptors) - atom_formal_charges.keys()
    if missing:
        raise ValueError(f"role atoms missing from atom_formal_charges: {sorted(missing)}")

    roles: Dict[str, Tuple[int, Optional[int]]] = {}
    for atom, charge in sorted(atom_formal_charges.items()):
        mask = (
            (1 if atom in donors else 0)
            | (2 if atom in acceptors else 0)
            | (4 if charge is not None and charge > 0 else 0)
            | (8 if charge is not None and charge < 0 else 0)
        )
        if mask:
            roles[atom] = (mask, charge)
    return roles


def encode_state_data(
    smiles: Optional[str],
    h_geom: List[list],
    atom_roles: Dict[str, Tuple[int, Optional[int]]],
    dictionary: bytes,
) -> bytes:
    """Encode a pH-range payload as dictionary-compressed UTF-8 JSON."""
    payload = json.dumps([smiles, h_geom, atom_roles], separators=(",", ":"))
    compressor = zlib.compressobj(level=_ZLIB_LEVEL, zdict=dictionary)
    return compressor.compress(payload.encode("utf-8")) + compressor.flush()


def _remove_sqlite_artifacts(path: Path, *, include_main: bool) -> List[str]:
    """
    Remove SQLite-related files for a database path and return the paths actually deleted.
    If include_main is True, the main database file is removed too.
    Otherwise, only possible SQLite sidecar files are removed.
    """
    candidate_paths = [
        Path(str(path) + suffix)
        for suffix in ("-journal", "-wal", "-shm")
    ] # Candidate files to delete

    if include_main:
        candidate_paths.insert(0, path)

    removed = []
    for p in candidate_paths:
        if p.exists():
            p.unlink() # Remove the file in the p path
            removed.append(str(p)) # List of removed files

    return removed


def _existing_sqlite_sidecars(path: Path) -> List[Path]:
    """Return SQLite sidecar files currently present for a database path."""
    return [
        sidecar
        for suffix in ("-journal", "-wal", "-shm")
        if (sidecar := Path(str(path) + suffix)).exists()
    ]


def _make_temp_output_path(final_output: Path) -> Path:
    """Create a unique staged database path beside the final output."""
    fd, name = tempfile.mkstemp(
        prefix=f".{final_output.name}.",
        suffix=".tmp",
        dir=final_output.parent,
    )
    os.close(fd)
    return Path(name)


def _infer_grid_step(sorted_ph_values: List[float]) -> Optional[float]:
    """Infer the pH grid step from sorted unique pH values."""
    if len(sorted_ph_values) < 2:
        return None

    deltas = []
    for i in range(1, len(sorted_ph_values)):
        delta = sorted_ph_values[i] - sorted_ph_values[i - 1]
        if delta > 0:
            deltas.append(delta)
    if not deltas:
        return None
    return min(deltas)


def _encode_state_ranges(
    point_state_pairs: List[Tuple[float, int]],
    grid_step: Optional[float],
) -> List[Tuple[float, float, int]]:
    """
    Collapse sorted (pH, state_id) points into contiguous same-state pH ranges.
    Points merge only when they have the same state and are adjacent on the pH grid. 
    """
    if not point_state_pairs:
        return [] # Gives an empty list if there are no pH/state pairs

    ranges: List[Tuple[float, float, int]] = [] # List of pH ranges for each state
    ph_start, current_state = point_state_pairs[0] # Marks where first range starts, and first state
    ph_end = ph_start # Initializing first range end
    eps = 1e-9

    for pH, state_id in point_state_pairs[1:]:
        contiguous = (
            grid_step is None
            or abs((pH - ph_end) - grid_step) <= max(eps, abs(grid_step) * 1e-6)
        )
        if state_id == current_state and contiguous: # If it's the same contiguous state, extend the current range
            ph_end = pH
            continue
        ranges.append((ph_start, ph_end, current_state)) # Close the previous range
        ph_start = pH # Start new range for new state
        ph_end = pH
        current_state = state_id

    ranges.append((ph_start, ph_end, current_state)) # Close last range
    return ranges


def create_database(db_path: Path, dictionary: bytes) -> sqlite3.Connection:
    """Create the lookup schema and store its shared dictionary."""
    if not 0 < len(dictionary) <= 32768:
        raise ValueError("The zlib dictionary must contain 1 to 32768 bytes")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(f"PRAGMA page_size={_DATABASE_PAGE_SIZE}")
        journal_mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        if journal_mode.lower() != "delete":
            raise RuntimeError(f"Could not enable DELETE journal mode: {journal_mode}")

        conn.executescript("""
            CREATE TABLE state_lookup (
                state_pk    INTEGER PRIMARY KEY,
                compound_id TEXT NOT NULL,
                ph_min      REAL NOT NULL,
                ph_max      REAL NOT NULL,
                state_data  BLOB NOT NULL,
                CHECK (ph_max >= ph_min),
                UNIQUE(compound_id, ph_min)
            );
            CREATE TABLE blob_dictionary (
                id         INTEGER PRIMARY KEY CHECK (id = 1),
                dictionary BLOB NOT NULL
            );
        """)
        conn.execute("INSERT INTO blob_dictionary VALUES (1, ?)", (dictionary,))
        conn.execute(f"PRAGMA user_version={DATABASE_FORMAT_VERSION}")
        conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


def process_json_file(json_path: Path, conn: sqlite3.Connection, dictionary: bytes) -> None:
    """Process a single JSON file and insert state/range rows into state_lookup."""
    logger.info(f"Processing {json_path.name}")  # Keeping track of the JSONs being processed

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)  # JSON loaded as python dictionary

    compound_id = data["compound_id"]  # Compound ID is mandatory
    states = data.get("states", [])
    ph_map = data.get("ph_map", {})

    if not states:
        logger.warning(f"No states found for {compound_id}")
        return
    if not ph_map:
        logger.warning(f"No pH map found for {compound_id}")
        return

    # --- Collecting everything in Python before touching the DB ---
    states_by_id: Dict[int, dict] = {}
    for s in states:
        state_id = int(s["state_id"])
        if state_id in states_by_id:
            raise ValueError(
                f"State {state_id} is duplicated in states list for compound {compound_id}"
            )
        states_by_id[state_id] = s

    all_ph_values: Set[float] = set()
    point_by_ph: Dict[float, int] = {}

    for ph_key, sid in ph_map.items():
        pH = float(ph_key)
        all_ph_values.add(pH)

        if sid in (None, "", "none"):  # In case there is no state id
            continue

        state_id = int(sid)
        if state_id not in states_by_id:
            raise ValueError(
                f"State {sid} referenced by ph_map for compound {compound_id} "
                "does not exist in states list"
            )
        point_by_ph[pH] = state_id

    sorted_point_state_pairs = sorted(point_by_ph.items())
    grid_step = _infer_grid_step(sorted(all_ph_values))
    ph_ranges = _encode_state_ranges(sorted_point_state_pairs, grid_step)

    total_h = 0
    rows = []

    for ph_min, ph_max, state_id in ph_ranges:
        s = states_by_id[state_id]
        smiles = s.get("smiles_canonical")
        h_list = s.get("all_h", [])
        total_h += len(h_list)  # Add the number of H records in this state to the total
        h_geom = _hydrogen_geometry(h_list)
        if "atom_formal_charges" not in s:
            raise ValueError(f"{compound_id} state {state_id} is missing atom_formal_charges")
        try:
            atom_roles = _atom_roles(
                set(s.get("hbond_donors", [])),
                set(s.get("hbond_acceptors", [])),
                s["atom_formal_charges"],
            )
        except ValueError as exc:
            raise ValueError(f"{compound_id} state {state_id}: {exc}") from exc
        state_data = encode_state_data(smiles, h_geom, atom_roles, dictionary)
        rows.append((compound_id, ph_min, ph_max, state_data))

    conn.executemany(
        """INSERT INTO state_lookup
           (compound_id, ph_min, ph_max, state_data)
           VALUES (?, ?, ?, ?)""",
        rows,
    )

    logger.info(
        "  %s: %d state(s), %d pH range(s), %d H record(s)",
        compound_id,
        len(states),
        len(ph_ranges),
        total_h,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert pH-aware hydrogen JSON files to a SQLite lookup database"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing JSON files"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ph_hydrogen_dict.db"),
        help="Output SQLite database file (default: ph_hydrogen_dict.db)"
    )
    
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()

    if not args.input_dir.exists():
        logger.error(f"Input directory not found: {args.input_dir}")
        return 1

    json_files = sorted(args.input_dir.glob("*.json"))
    if not json_files:
        logger.error(f"No JSON files found in {args.input_dir}")
        return 1

    final_output = args.output.expanduser().resolve()
    final_output.parent.mkdir(parents=True, exist_ok=True)  # Creates the output folder if it doesn't exist
    temp_output = _make_temp_output_path(final_output)

    conn: Optional[sqlite3.Connection] = None
    failed_files = 0
    failed_names: List[str] = []  # Names of the files that failed

    try:
        logger.info("Creating staged database: %s", temp_output)
        dictionary = STATE_DICTIONARY_PATH.read_bytes()
        conn = create_database(temp_output, dictionary)

        # Process all JSON files
        logger.info(f"Found {len(json_files)} JSON files to process")

        conn.execute("BEGIN")
        for json_path in json_files: 
            try:
                conn.execute("SAVEPOINT one_file")  # Creates a rollback point before processing this JSON
                process_json_file(json_path, conn, dictionary)
                conn.execute("RELEASE SAVEPOINT one_file")  # Releases the rollback point if the JSON succeeds
            except Exception as e:
                failed_files += 1
                failed_names.append(json_path.name)
                conn.execute("ROLLBACK TO SAVEPOINT one_file")
                conn.execute("RELEASE SAVEPOINT one_file")
                logger.error(f"Error processing {json_path.name}: {e}")
                import traceback
                traceback.print_exc()

        if failed_files:
            conn.rollback()
            raise RuntimeError(
                "Database build aborted because one or more JSON files failed to process"
            )

        conn.commit()
        logger.info("Running VACUUM for final compaction")
        conn.execute("VACUUM")
    except Exception as exc:
        if conn is not None:
            conn.close()
        removed_temp = _remove_sqlite_artifacts(temp_output, include_main=True)
        if removed_temp:
            logger.info(
                "Removed staged database artifacts after failure: %s",
                ", ".join(removed_temp),
            )
        if failed_files:
            logger.error(
                "Database build failed: %d/%d file(s) failed",
                failed_files,
                len(json_files),
            )
            logger.error("Failed files: %s", ", ".join(failed_names))
        else:
            logger.error("Database build failed before completion: %s", exc)
        logger.error("Existing database left unchanged: %s", final_output)
        return 2
    else:
        conn.close()

    try:
        staged_sidecars = _existing_sqlite_sidecars(temp_output)
        if staged_sidecars:
            raise RuntimeError(
                "Staged database still has SQLite sidecars after closing: "
                + ", ".join(map(str, staged_sidecars))
            )

        output_sidecars = _existing_sqlite_sidecars(final_output)
        if output_sidecars:
            raise RuntimeError(
                "Output database appears active or requires SQLite recovery; "
                "refusing to replace it while sidecars exist: "
                + ", ".join(map(str, output_sidecars))
            )
        os.replace(temp_output, final_output)
    except Exception as exc:
        removed_temp = _remove_sqlite_artifacts(temp_output, include_main=True)
        if removed_temp:
            logger.info(
                "Removed staged database artifacts after publish failure: %s",
                ", ".join(removed_temp),
            )
        logger.error("Failed to publish staged database: %s", exc)
        logger.error("Existing database left unchanged: %s", final_output)
        return 2

    logger.info(f"Database created successfully: {final_output}")

    # Print summary
    conn = sqlite3.connect(final_output)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT COUNT(DISTINCT compound_id), COUNT(*), COALESCE(SUM(LENGTH(state_data)), 0)
        FROM state_lookup
    """)
    num_compounds, num_state_ranges, state_data_bytes = cursor.fetchone()

    logger.info("\nDatabase summary:")
    logger.info(f"  Compounds:                {num_compounds}")
    logger.info(f"  State/range rows:         {num_state_ranges}")
    logger.info(f"  State blobs total:        {state_data_bytes / 1024:.1f} KiB")
    logger.info(f"  Database file size:       {final_output.stat().st_size / 1_000_000:.2f} MB")
    
    conn.close()

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
