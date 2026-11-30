#!/usr/bin/env python3
"""Convert downloaded gzip-compressed mmCIF files to legacy PDB files.

Biopython writes coordinates; explicit mmCIF disulfide connections are added
back as SSBOND records. The source mmCIF files are never modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.Polypeptide import is_aa


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "rcsb_mmcif_gz"
DEFAULT_OUTPUT = ROOT / "data"


class ProteinResiduesOnly(Select):
    """Keep standard and recognized modified amino-acid residues only."""
    def accept_residue(self, residue):
        return int(is_aa(residue, standard=False))


def values(cif_dict: dict, key: str, n: int) -> list[str]:
    raw = cif_dict.get(key, [])
    if isinstance(raw, str):
        raw = [raw]
    if not raw:
        return ["?"] * n
    if len(raw) == 1 and n > 1:
        raw = raw * n
    if len(raw) != n:
        raise ValueError(f"mmCIF field {key} has {len(raw)} values; expected {n}")
    return [str(v) for v in raw]


def clean_id(value: str) -> str:
    return "" if value in (".", "?", "", "None") else value


def extract_ssbond_records(cif_dict: dict) -> list[str]:
    types = cif_dict.get("_struct_conn.conn_type_id", [])
    if isinstance(types, str):
        types = [types]
    n = len(types)
    if n == 0:
        return []
    fields = {
        "type": types,
        "atom1": values(cif_dict, "_struct_conn.ptnr1_label_atom_id", n),
        "comp1": values(cif_dict, "_struct_conn.ptnr1_auth_comp_id", n),
        "chain1": values(cif_dict, "_struct_conn.ptnr1_auth_asym_id", n),
        "seq1": values(cif_dict, "_struct_conn.ptnr1_auth_seq_id", n),
        "ins1": values(cif_dict, "_struct_conn.pdbx_ptnr1_PDB_ins_code", n),
        "atom2": values(cif_dict, "_struct_conn.ptnr2_label_atom_id", n),
        "comp2": values(cif_dict, "_struct_conn.ptnr2_auth_comp_id", n),
        "chain2": values(cif_dict, "_struct_conn.ptnr2_auth_asym_id", n),
        "seq2": values(cif_dict, "_struct_conn.ptnr2_auth_seq_id", n),
        "ins2": values(cif_dict, "_struct_conn.pdbx_ptnr2_PDB_ins_code", n),
        "dist": values(cif_dict, "_struct_conn.pdbx_dist_value", n),
    }
    records = []
    serial = 0
    for i in range(n):
        if fields["type"][i].lower() not in {"disulf", "disulfide"}:
            continue
        if (fields["comp1"][i].upper() != "CYS" or fields["comp2"][i].upper() != "CYS"
                or fields["atom1"][i].upper() != "SG" or fields["atom2"][i].upper() != "SG"):
            continue
        chain1, chain2 = clean_id(fields["chain1"][i]), clean_id(fields["chain2"][i])
        if len(chain1) > 1 or len(chain2) > 1:
            raise ValueError(f"Legacy PDB cannot represent chain IDs {chain1!r}, {chain2!r}")
        try:
            seq1, seq2 = int(fields["seq1"][i]), int(fields["seq2"][i])
        except ValueError as exc:
            raise ValueError(f"Non-numeric auth residue number in disulfide connection: {exc}") from exc
        ins1, ins2 = clean_id(fields["ins1"][i]), clean_id(fields["ins2"][i])
        ins1 = " " if not ins1 else ins1
        ins2 = " " if not ins2 else ins2
        if len(ins1) != 1 or len(ins2) != 1:
            raise ValueError(f"Legacy PDB cannot represent insertion codes {ins1!r}, {ins2!r}")
        if not (-999 <= seq1 <= 9999 and -999 <= seq2 <= 9999):
            raise ValueError(f"Residue number outside legacy PDB range: {seq1}, {seq2}")
        serial += 1
        # Standard PDB columns: residue/chain/author numbering and S-S distance.
        dist = clean_id(fields["dist"][i])
        try:
            dist_field = f"{float(dist):5.2f}"
        except (ValueError, TypeError):
            dist_field = " " * 5
        cols = [" "] * 80
        cols[0:6] = "SSBOND"
        cols[7:10] = f"{serial:3d}"
        cols[11:14] = "CYS"
        cols[15] = chain1 or " "
        cols[17:21] = f"{seq1:4d}"
        cols[21] = ins1
        cols[25:28] = "CYS"
        cols[29] = chain2 or " "
        cols[31:35] = f"{seq2:4d}"
        cols[35] = ins2
        cols[59:65] = f"{'1555':>6}"
        cols[66:72] = f"{'1555':>6}"
        cols[73:78] = dist_field
        records.append("".join(cols).rstrip() + "\n")
    return records


def convert_one(source: Path, output: Path, force: bool) -> dict:
    pdb_id = source.name[:-7].upper() if source.name.lower().endswith(".cif.gz") else source.stem.upper()
    target = output / f"{pdb_id}.pdb"
    if target.exists() and not force:
        return {"pdb_id": pdb_id, "status": "skipped_existing", "pdb_path": str(target)}
    parser = MMCIFParser(QUIET=True)
    with gzip.open(source, "rt", encoding="utf-8", errors="replace") as handle:
        structure = parser.get_structure(pdb_id, handle)
    ssbond_records = extract_ssbond_records(parser._mmcif_dict)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", dir=output,
                                     prefix=f".{pdb_id.lower()}.", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(tmp_path), select=ProteinResiduesOnly())
        coordinate_lines = tmp_path.read_text(encoding="ascii", errors="replace").splitlines(keepends=True)
        header = f"HEADER    CONVERTED FROM PDBx/mmCIF ENTRY {pdb_id[:4]:<40}\n"
        output_lines = [header, *ssbond_records, *coordinate_lines]
        tmp_path.write_text("".join(output_lines), encoding="ascii")

        # PDBIO emits the fixed-column coordinate records. Count selected protein
        # atoms from the parsed structure instead of parsing every output file a
        # second time, which is a substantial cost over tens of thousands of files.
        atom_count = sum(1 for residue in structure.get_residues()
                         if is_aa(residue, standard=False) for _ in residue.get_atoms())
        output_ssbond_count = sum(1 for line in output_lines if line.startswith("SSBOND"))
        if atom_count == 0:
            raise ValueError("Converted PDB contains no atoms")
        if output_ssbond_count != len(ssbond_records):
            raise ValueError("SSBOND record count mismatch")
        if not any(line.startswith(("ATOM  ", "HETATM")) for line in coordinate_lines):
            raise ValueError("Converted PDB contains no coordinate records")
        os.replace(tmp_path, target)
        return {"pdb_id": pdb_id, "status": "converted", "source": str(source),
                "pdb_path": str(target), "models": len(structure), "atoms": atom_count,
                "ssbond_records": len(ssbond_records), "bytes": target.stat().st_size}
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ids-file", type=Path,
                        help="Optional newline-delimited PDB IDs; convert only these entries")
    parser.add_argument("--workers", type=int, default=32,
                        help="Number of files to convert concurrently (default: 32)")
    parser.add_argument("--force", action="store_true", help="Replace existing PDB files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.ids_file:
        requested = {line.strip().upper() for line in args.ids_file.read_text().splitlines()
                     if line.strip()}
        available = {path.name[:-7].upper(): path for path in args.input_dir.glob("*.cif.gz")}
        missing = requested - available.keys()
        if missing:
            parser.error(f"{len(missing)} requested IDs are missing from {args.input_dir}; first: {sorted(missing)[:10]}")
        sources = sorted((available[pdb_id] for pdb_id in requested), key=lambda p: p.name)
    else:
        sources = sorted(args.input_dir.glob("*.cif.gz"))
    if not sources:
        parser.error(f"No .cif.gz files found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(convert_one, source, args.output_dir, args.force): source
                   for source in sources}
        for i, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {"pdb_id": source.name[:-7].upper(), "status": "failed",
                       "source": str(source), "error": f"{type(exc).__name__}: {exc}"}
            rows.append(row)
            print(f"[{i}/{len(sources)}] {row['pdb_id']}: {row['status']}"
                  + (f" ({row.get('error')})" if row['status'] == 'failed' else ""), flush=True)

    manifest = args.output_dir / "conversion_manifest.csv"
    columns = sorted({key for row in rows for key in row})
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"input_dir": str(args.input_dir.resolve()), "output_dir": str(args.output_dir.resolve()),
               "input_count": len(sources), "converted": sum(r["status"] == "converted" for r in rows),
               "skipped_existing": sum(r["status"] == "skipped_existing" for r in rows),
               "failed": sum(r["status"] == "failed" for r in rows),
               "note": "Protein amino-acid coordinates and explicit disulfide SSBOND records are written to legacy PDB; non-protein ligands/waters are omitted and source mmCIF is preserved."}
    (args.output_dir / "conversion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
