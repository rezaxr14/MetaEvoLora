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
    "task_text": ("problem_statement", "issue", "task", "description", "prompt"),
}


def normalize(value: object, *, code: bool = False) -> str:
    """Normalize text without erasing case-sensitive code distinctions."""
    if value is None:
        return ""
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
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows += 1
        result = fingerprint(json.loads(line))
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.jsonl), indent=2))
