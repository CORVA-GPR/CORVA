"""Verify a public evidence manifest and scan for identifying/token-array data."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-records", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--private-identifier", action="append", default=[])
    args = parser.parse_args()
    public = Path(args.public_records).resolve()
    manifest = json.loads((public / "export_manifest.json").read_text())
    names = [row["path"] for row in manifest["files"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate exported manifest path")
    failures = []
    for row in manifest["files"]:
        path = (public / row["path"]).resolve()
        if not path.is_relative_to(public) or not path.is_file() or digest(path) != row["export_sha256"]:
            failures.append({"path": row["path"], "check": "manifest_content_hash"})
    identifiers = set(args.private_identifier + [Path.home().name, socket.gethostname(), socket.gethostname().split(".")[0]])
    identifiers = [value.lower().encode() for value in identifiers if value]
    credentials = [re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}"), re.compile(rb"\bhf_[A-Za-z0-9]{20,}"),
                   re.compile(rb"\bBearer\s+[A-Za-z0-9._~+/-]{20,}", re.I)]
    token_arrays = re.compile(r'''(?:\\?["'])(?:prompt_token_ids|generated_token_ids)(?:\\?["'])\s*:\s*\[''')
    files = [p for p in public.rglob("*") if p.is_file()]
    expected = set(names) | {"export_manifest.json", "README.md"}
    for path in files:
        relative = path.relative_to(public).as_posix()
        if relative not in expected:
            failures.append({"path": relative, "check": "unlisted_file"})
        raw = path.read_bytes()
        combined = relative.encode() + b"\n" + raw
        if any(value in combined.lower() for value in identifiers):
            failures.append({"path": relative, "check": "private_identifier"})
        if b"/Users/" in combined or b"/home/" in combined or b"/var/folders/" in combined:
            failures.append({"path": relative, "check": "machine_home_or_temporary_path"})
        if any(pattern.search(raw) for pattern in credentials):
            failures.append({"path": relative, "check": "credential_shaped_string"})
        if token_arrays.search(raw.decode("utf-8", errors="replace")):
            failures.append({"path": relative, "check": "reconstructable_token_array"})
        if path.suffix in {".sqlite", ".sqlite3", ".db"} or re.search(r"\.(sqlite|sqlite3|db)-(wal|shm)$", path.name):
            failures.append({"path": relative, "check": "sqlite_state"})
    report = {"kind": "public_evidence_hash_and_privacy_audit", "passed": not failures,
              "manifest_files_verified": len(names), "all_files_scanned": len(files),
              "controller_attempts": len(manifest["controller_attempt_inventory"]),
              "public_evaluation_labels_included": manifest["public_evaluation_labels_included"],
              "checks": ["manifest SHA-256", "private identifiers in filenames and bytes", "home/temp paths",
                         "credential patterns", "token arrays including serialized JSON strings", "SQLite exclusions"],
              "failure_count": len(failures), "failures": failures,
              "export_manifest_sha256": digest(public / "export_manifest.json"),
              "audit_program_sha256": digest(Path(__file__)),
              "scope": "Pattern scan of actual released files; not a proof against every possible identifying signal"}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
