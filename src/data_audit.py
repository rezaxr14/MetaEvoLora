"""Small-file provenance and duplicate audit helper.

Input records are JSON Lines. The script reports duplicate records and
field-level collisions for repository, task, commit, patch, and task text.
Missing metadata is omitted from fingerprints instead of being treated as a
shared empty value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


FIELD_ALIASES = {
    "repo": ("repo", "repository", "repo_name", "base_repo", "repository_url"),
    "task": ("instance_id", "task_id", "instance", "problem_id"),
    "commit": ("commit", "base_commit", "commit_hash", "base_sha"),
    "patch": ("model_patch", "patch", "diff", "gold_patch"),
    "task_text": ("problem_statement", "issue", "task", "description", "prompt", "messages"),
}


def normalize(value: object, *, code: bool = False) -> str:
    """Normalize text without erasing case-sensitive code distinctions."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    text = unicodedata.normalize("NFKC", str(value)).replace("\r\n", "\n").replace("\r", "\n")
    if code:
        return "\n".join(line.rstrip() for line in text.strip().split("\n"))
    return re.sub(r"\s+", " ", text.strip().lower())


def _first(record: dict, aliases: tuple[str, ...]) -> object:
    for key in aliases:
        value = record.get(key)
        if value is not None and str(value).strip():
            return value
    return None


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _iter_jsonl(path: Path):
    """Yield JSONL records one at a time with file/line context on errors."""
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL record") from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object, "
                    f"got {type(record).__name__}"
                )
            yield record


def fingerprint(record: dict) -> dict:
    fields = {}
    for name, aliases in FIELD_ALIASES.items():
        value = _first(record, aliases)
        if name == "patch" and isinstance(value, dict):
            value = value.get("patch", value)
        if name == "task_text" and isinstance(value, list):
            user_messages = [
                item.get("content", "")
                for item in value
                if isinstance(item, dict) and item.get("role") == "user"
            ]
            value = user_messages or value
        normalized = normalize(value, code=name == "patch")
        if name == "repo":
            normalized = re.sub(r"^https?://", "", normalized).removesuffix(".git").strip("/")
            normalized = re.sub(r"^(www\.)?github\.com/", "", normalized)
        elif name == "commit":
            normalized = normalized.lower()
        if normalized:
            fields[name] = normalized

    # Rows without shared identifying fields cannot be meaningfully deduplicated.
    identity = "\n".join(f"{key}:{value}" for key, value in sorted(fields.items()))
    return {
        **fields,
        "fingerprint": _sha256(identity) if identity else None,
        "field_fingerprints": {key: _sha256(value) for key, value in fields.items()},
    }


def audit(path: Path) -> dict:
    seen: dict[str, int] = {}
    seen_fields: dict[str, dict[str, int]] = {key: {} for key in FIELD_ALIASES}
    rows = 0
    duplicates = 0
    unidentifiable = 0
    for record in _iter_jsonl(path):
        rows += 1
        result = fingerprint(record)
        key = result["fingerprint"]
        if key is None:
            unidentifiable += 1
        else:
            duplicates += int(key in seen)
            seen[key] = seen.get(key, 0) + 1
        for field, digest in result["field_fingerprints"].items():
            seen_fields[field][digest] = seen_fields[field].get(digest, 0) + 1
    return {
        "path": str(path),
        "rows": rows,
        "unique_fingerprints": len(seen),
        "duplicate_rows": duplicates,
        "unidentifiable_rows": unidentifiable,
        "field_duplicate_rows": {
            field: sum(count - 1 for count in counts.values() if count > 1)
            for field, counts in seen_fields.items()
        },
    }


def compare(left_path: Path, right_path: Path) -> dict:
    """Count exact cross-file overlaps, suitable for leakage preflight."""
    leakage_fields = ("repo", "task", "commit", "patch")
    right_values: dict[str, set[str]] = {field: set() for field in leakage_fields}
    right_rows = 0
    for record in _iter_jsonl(right_path):
        right_rows += 1
        fields = fingerprint(record)
        for field in leakage_fields:
            digest = fields["field_fingerprints"].get(field)
            if digest:
                right_values[field].add(digest)

    left_rows = 0
    unidentifiable_rows = 0
    overlapping_rows: set[int] = set()
    field_overlap_rows = {field: 0 for field in leakage_fields}
    for fields in (fingerprint(record) for record in _iter_jsonl(left_path)):
        left_rows += 1
        identified = False
        for field in leakage_fields:
            digest = fields["field_fingerprints"].get(field)
            if digest is None:
                continue
            identified = True
            if digest in right_values[field]:
                field_overlap_rows[field] += 1
                overlapping_rows.add(left_rows)
        if not identified:
            unidentifiable_rows += 1

    return {
        "left_path": str(left_path),
        "right_path": str(right_path),
        "left_rows": left_rows,
        "right_rows": right_rows,
        "overlapping_left_rows": len(overlapping_rows),
        "field_overlap_rows": field_overlap_rows,
        "unidentifiable_left_rows": unidentifiable_rows,
        "policy": "quarantine any left row sharing repo, task, commit, or patch; review unidentifiable rows",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--against", type=Path, help="compare this JSONL file with another dataset or held-out set")
    args = parser.parse_args()
    result = compare(args.jsonl, args.against) if args.against else audit(args.jsonl)
    print(json.dumps(result, indent=2))
