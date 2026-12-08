"""Materialize deterministic repository-disjoint splits from JSONL records.

This helper does not download data or decide whether a source is licensed or
high quality. Rows without a repository identifier are quarantined, and exact
repository/task/commit/patch collisions within or against held-out data prevent
publication.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import tempfile
from numbers import Integral, Real
from pathlib import Path

from src.data_audit import compare, fingerprint


SPLITS = ("train", "validation", "test")


def _iter_records(path: Path):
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
                    f"{path}:{line_number}: expected a JSON object, got {type(record).__name__}"
                )
            yield line_number, line, record


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    """Persist directory entries on filesystems that support directory fsync."""
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            unsupported = {errno.EINVAL, getattr(errno, "ENOTSUP", errno.EINVAL)}
            if exc.errno not in unsupported:
                raise
    finally:
        os.close(descriptor)


def _validate_proportions(train: float, validation: float, test: float) -> dict[str, float]:
    values = {"train": train, "validation": validation, "test": test}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} proportion must be finite and positive")
    if not math.isclose(sum(values.values()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("train, validation, and test proportions must sum to 1")
    return {name: float(value) for name, value in values.items()}


def _assign_repositories(
    repository_sizes: dict[str, int], proportions: dict[str, float], seed: int
) -> dict[str, str]:
    if len(repository_sizes) < len(SPLITS):
        raise ValueError("at least three identifiable repositories are required for non-empty splits")
    total_rows = sum(repository_sizes.values())
    targets = {name: total_rows * proportions[name] for name in SPLITS}
    counts = {name: 0 for name in SPLITS}
    groups = sorted(
        repository_sizes,
        key=lambda repo: (
            -repository_sizes[repo],
            hashlib.sha256(f"{seed}\0{repo}".encode("utf-8")).hexdigest(),
        ),
    )
    assignments = {}
    assigned_group_counts = {name: 0 for name in SPLITS}
    for index, repository in enumerate(groups):
        unassigned_groups = len(groups) - index
        empty_splits = [name for name in SPLITS if assigned_group_counts[name] == 0]
        eligible = empty_splits if unassigned_groups <= len(empty_splits) else list(SPLITS)
        split = max(eligible, key=lambda name: (targets[name] - counts[name], -SPLITS.index(name)))
        assignments[repository] = split
        counts[split] += repository_sizes[repository]
        assigned_group_counts[split] += 1
    return assignments


def materialize_splits(
    source: Path,
    output: Path,
    *,
    seed: int,
    heldout: Path | None = None,
    train: float = 0.8,
    validation: float = 0.1,
    test: float = 0.1,
) -> dict:
    """Write train/validation/test/quarantine JSONL plus a reproducible manifest.

    ``output`` must not already exist. Temporary files are removed if parsing,
    overlap validation, or publication fails. Completed files are synced before
    the staging directory is atomically renamed into place.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    source = Path(source)
    output = Path(output)
    heldout = Path(heldout) if heldout is not None else None
    if not source.is_file():
        raise FileNotFoundError(source)
    if heldout is not None:
        if not heldout.is_file():
            raise FileNotFoundError(heldout)
        if source.resolve() == heldout.resolve():
            raise ValueError("source and held-out files must be different")
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    proportions = _validate_proportions(train, validation, test)
    input_digest = _sha256_file(source)
    heldout_digest = _sha256_file(heldout) if heldout is not None else None
    heldout_audit = None
    if heldout is not None:
        heldout_audit = compare(source, heldout)
        heldout_audit["left_path"] = source.name
        heldout_audit["right_path"] = heldout.name
        if heldout_audit["overlapping_left_rows"]:
            raise ValueError(
                "candidate JSONL overlaps held-out data on repository, task, commit, or patch; "
                "filter or quarantine overlapping rows before splitting"
            )

    repository_sizes: dict[str, int] = {}
    row_count = 0
    for _line_number, _line, record in _iter_records(source):
        row_count += 1
        repository = fingerprint(record).get("repo")
        if repository is None:
            continue
        repository_sizes[repository] = repository_sizes.get(repository, 0) + 1
    if not row_count:
        raise ValueError("input JSONL contains no records")
    assignments = _assign_repositories(repository_sizes, proportions, int(seed))

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        counts = {name: 0 for name in (*SPLITS, "quarantine")}
        handles = {
            name: (temporary / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n")
            for name in (*SPLITS, "quarantine")
        }
        row_index = (temporary / "row_assignments.jsonl").open("w", encoding="utf-8", newline="\n")
        try:
            for line_number, line, record in _iter_records(source):
                identity = fingerprint(record)
                repository = identity.get("repo")
                split = assignments.get(repository, "quarantine")
                normalized_line = line.rstrip("\r\n")
                handles[split].write(normalized_line + "\n")
                row_index.write(json.dumps({
                    "input_line": line_number,
                    "row_sha256": hashlib.sha256(normalized_line.encode("utf-8")).hexdigest(),
                    "repository_sha256": identity["field_fingerprints"].get("repo"),
                    "split": split,
                }, sort_keys=True, allow_nan=False) + "\n")
                counts[split] += 1
            for stream in (*handles.values(), row_index):
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            for stream in handles.values():
                stream.close()
            row_index.close()

        if _sha256_file(source) != input_digest:
            raise RuntimeError("input changed while split files were being generated")
        if heldout is not None and _sha256_file(heldout) != heldout_digest:
            raise RuntimeError("held-out input changed while split files were being generated")

        overlap_audits = []
        for left_index, left in enumerate(SPLITS):
            for right in SPLITS[left_index + 1 :]:
                audit = compare(temporary / f"{left}.jsonl", temporary / f"{right}.jsonl")
                audit["left_path"] = f"{left}.jsonl"
                audit["right_path"] = f"{right}.jsonl"
                overlap_audits.append(audit)
                if audit["overlapping_left_rows"]:
                    raise ValueError(
                        f"exact leakage found between {left} and {right}: "
                        f"{audit['overlapping_left_rows']} rows overlap"
                    )

        file_hashes = {
            filename: _sha256_file(temporary / filename)
            for filename in (
                *(f"{name}.jsonl" for name in (*SPLITS, "quarantine")),
                "row_assignments.jsonl",
            )
        }
        splittable_row_count = sum(counts[name] for name in SPLITS)
        actual_proportions = {
            name: counts[name] / splittable_row_count for name in SPLITS
        }
        manifest = {
            "schema_version": 4,
            "policy": "repository_disjoint_then_exact_task_commit_patch_disjoint",
            "input": {"name": source.name, "sha256": input_digest},
            "heldout_input": (
                {"name": heldout.name, "sha256": heldout_digest} if heldout is not None else None
            ),
            "heldout_exact_overlap_audit": heldout_audit,
            "seed": int(seed),
            "proportions": proportions,
            "actual_proportions": actual_proportions,
            "absolute_proportion_deviation": {
                name: abs(actual_proportions[name] - proportions[name]) for name in SPLITS
            },
            "row_count": row_count,
            "splittable_row_count": splittable_row_count,
            "row_counts": counts,
            "quarantine_proportion": counts["quarantine"] / row_count,
            "repository_count": len(repository_sizes),
            "repository_counts": {
                name: sum(1 for split in assignments.values() if split == name)
                for name in SPLITS
            },
            "repository_assignments": dict(sorted(assignments.items())),
            "quarantine_reason": "repository identifier missing or unrecognized",
            "cross_split_exact_overlap_audits": overlap_audits,
            "row_assignment_index": "row_assignments.jsonl",
            "file_sha256": file_hashes,
        }
        with (temporary / "manifest.json").open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(temporary)
        os.replace(temporary, output)
        _fsync_directory(output.parent)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="materialized JSONL file to split")
    parser.add_argument("output", type=Path, help="new output directory; must not already exist")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--against", type=Path, help="held-out JSONL file; any exact overlap blocks output")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()
    manifest = materialize_splits(
        args.jsonl,
        args.output,
        seed=args.seed,
        heldout=args.against,
        train=args.train,
        validation=args.validation,
        test=args.test,
    )
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote splits and manifest to {args.output}")


if __name__ == "__main__":
    main()
