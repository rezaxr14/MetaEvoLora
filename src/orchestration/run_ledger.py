"""Crash-recoverable, serial run-level budget ledger for task sessions."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Mapping

from .budget import ExperimentBudget


class RunBudgetLedger:
    """Persist run budget changes and reconcile one task trace at a time.

    A single controller process owns a ledger, and task attempts are serial.
    ``begin_task`` persists a pending
    marker before the caller launches ``evaluate_task``. The evaluator writes
    its initial trace checkpoint before starting an external command, so a
    restart can distinguish an unstarted task from a charged attempt.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        initial_budget: ExperimentBudget,
        budget: ExperimentBudget,
        limits: Mapping[str, int | float],
        entries: list[dict],
        pending: dict | None,
        created_at_utc: str,
        updated_at_utc: str,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self._initial_budget = self._copy_budget(initial_budget)
        self._budget = self._copy_budget(budget)
        self._limits = dict(limits)
        self._entries = [deepcopy(entry) for entry in entries]
        self._pending = None if pending is None else deepcopy(pending)
        self.created_at_utc = created_at_utc
        self.updated_at_utc = updated_at_utc

    @classmethod
    def create(
        cls,
        path: Path,
        *,
        run_id: str,
        initial_budget: ExperimentBudget | None = None,
        limits: Mapping[str, int | float] | None = None,
    ) -> "RunBudgetLedger":
        path = cls._path(path)
        if path.exists():
            raise FileExistsError(f"run ledger already exists: {path}")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        initial = cls._copy_budget(initial_budget or ExperimentBudget())
        normalized_limits = dict(limits or {})
        if initial.exceeds(normalized_limits):
            raise ValueError("initial budget already exceeds a configured run limit")
        now = cls._now()
        ledger = cls(
            path,
            run_id=run_id,
            initial_budget=initial,
            budget=initial,
            limits=normalized_limits,
            entries=[],
            pending=None,
            created_at_utc=now,
            updated_at_utc=now,
        )
        ledger._write()
        return ledger

    @classmethod
    def load(cls, path: Path) -> "RunBudgetLedger":
        path = cls._path(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read run budget ledger: {exc}") from exc
        expected = {
            "schema_version", "run_id", "initial_budget", "budget", "limits",
            "entries", "pending", "created_at_utc", "updated_at_utc",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("run budget ledger has an incomplete or unknown schema")
        if payload["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("unsupported run budget ledger schema version")
        run_id = payload["run_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run budget ledger has an invalid run_id")
        initial = cls._snapshot(payload["initial_budget"], "initial_budget")
        budget = cls._snapshot(payload["budget"], "budget")
        limits = payload["limits"]
        if not isinstance(limits, Mapping):
            raise ValueError("run budget ledger limits must be an object")
        try:
            initial_exceeded = initial.exceeds(limits)
            budget_exceeded = budget.exceeds(limits)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"run budget ledger has invalid limits: {exc}") from exc
        if initial_exceeded or budget_exceeded:
            raise ValueError("run budget ledger exceeds a configured run limit")
        entries = payload["entries"]
        if not isinstance(entries, list):
            raise ValueError("run budget ledger entries must be a list")
        cls._validate_entries(entries, initial, budget)
        pending = payload["pending"]
        if pending is not None:
            pending = cls._validate_pending(pending, budget)
            if any(entry.get("task_id") == pending["task_id"] for entry in entries):
                raise ValueError("pending task_id already exists in ledger entries")
            if any(entry.get("trace_path") == pending["trace_path"] for entry in entries):
                raise ValueError("pending trace_path already exists in ledger entries")
        for name in ("created_at_utc", "updated_at_utc"):
            if not isinstance(payload[name], str) or not payload[name]:
                raise ValueError(f"run budget ledger has an invalid {name}")
        return cls(
            path,
            run_id=run_id,
            initial_budget=initial,
            budget=budget,
            limits=limits,
            entries=entries,
            pending=pending,
            created_at_utc=payload["created_at_utc"],
            updated_at_utc=payload["updated_at_utc"],
        )

    @property
    def budget(self) -> ExperimentBudget:
        """Return a copy of the last committed run budget."""
        return self._copy_budget(self._budget)

    @property
    def limits(self) -> dict[str, int | float]:
        return dict(self._limits)

    @property
    def pending_task(self) -> dict | None:
        return None if self._pending is None else deepcopy(self._pending)

    def charge_external(self, *, reason: str, **increments: int | float) -> dict:
        """Record measured non-task costs, such as training tokens or GPU time."""
        if self._pending is not None:
            raise RuntimeError("reconcile the pending task before charging other costs")
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        if not increments:
            raise ValueError("an external charge must include at least one measured counter")
        before = self._budget.to_dict()
        after_budget = self._copy_budget(self._budget)
        after_budget.add(**increments)
        if after_budget.exceeds(self._limits):
            raise RuntimeError("external charge would exceed a configured run limit")
        after = after_budget.to_dict()
        entry = {
            "kind": "external_charge",
            "reason": reason,
            "before": before,
            "after": after,
            "delta": self._delta(before, after),
        }
        self._entries.append(entry)
        self._budget = after_budget
        self._touch_and_write()
        return deepcopy(entry)

    def begin_task(
        self,
        task_id: str,
        trace_path: Path,
        *,
        protected_roots: Sequence[Path],
    ) -> ExperimentBudget:
        """Persist task intent and return an isolated budget for evaluate_task."""
        if self._pending is not None:
            raise RuntimeError("a task is pending reconciliation; reconcile it before starting another")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if any(entry.get("task_id") == task_id for entry in self._entries):
            raise ValueError(f"task_id has already been recorded in this run: {task_id}")
        trace = self._path(trace_path)
        if trace.exists():
            raise FileExistsError(f"task trace already exists: {trace}")
        if isinstance(protected_roots, (str, bytes)) or not isinstance(protected_roots, Sequence) or not protected_roots:
            raise ValueError("protected_roots must list the task workspace and verifier harness")
        roots = []
        for root_path in protected_roots:
            if not isinstance(root_path, Path):
                raise TypeError("protected roots must be pathlib.Path objects")
            try:
                root = root_path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"protected root is unavailable: {root_path}") from exc
            if not root.is_dir():
                raise ValueError(f"protected root must be an existing directory: {root}")
            roots.append(root)
        for root in roots:
            if root == self.path or root in self.path.parents:
                raise ValueError(f"run ledger must be outside protected directory {root}")
            if root == trace or root in trace.parents:
                raise ValueError(f"task trace must be outside protected directory {root}")
        if any(entry.get("trace_path") == str(trace) for entry in self._entries):
            raise ValueError(f"trace path has already been recorded in this run: {trace}")
        if not self._can_charge(environment_rollouts=1):
            raise RuntimeError("environment rollout budget is exhausted")
        self._pending = {
            "task_id": task_id,
            "trace_path": str(trace),
            "budget_before": self._budget.to_dict(),
        }
        self._touch_and_write()
        return self._copy_budget(self._budget)

    def reconcile_pending(self) -> dict | None:
        """Commit a pending task's trace delta, or clear an unstarted task."""
        if self._pending is None:
            return None
        trace_path = Path(self._pending["trace_path"])
        if not trace_path.exists():
            cancelled = {"task_id": self._pending["task_id"], "status": "no_trace_unstarted"}
            self._pending = None
            self._touch_and_write()
            return cancelled

        try:
            payload = json.loads(trace_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read pending task trace: {exc}") from exc
        if not isinstance(payload, Mapping) or payload.get("task_id") != self._pending["task_id"]:
            raise ValueError("pending trace task_id does not match the run ledger")
        events = payload.get("events")
        if not isinstance(events, list) or not events or not isinstance(events[0], Mapping):
            raise ValueError("pending trace has no initial task-session checkpoint")
        start = events[0]
        if start.get("kind") != "task_session_started":
            raise ValueError("pending trace does not start with task_session_started")
        before = self._snapshot(start.get("budget_before"), "trace budget_before").to_dict()
        if before != self._pending["budget_before"] or before != self._budget.to_dict():
            raise ValueError("pending trace budget_before does not match the run ledger")

        recovered = self._snapshot(start.get("budget"), "trace initial budget")
        initial_delta = self._delta(before, recovered.to_dict())
        if initial_delta["environment_rollouts"] != 1 or any(
            value != 0
            for name, value in initial_delta.items()
            if name != "environment_rollouts"
        ):
            raise ValueError("initial task checkpoint must charge exactly one environment rollout")
        previous = recovered.to_dict()
        for index, event in enumerate(events[1:], start=1):
            if not isinstance(event, Mapping):
                raise ValueError(f"trace event {index} must be an object")
            if "budget" not in event:
                continue
            current = self._snapshot(event["budget"], f"trace event {index} budget")
            current_values = current.to_dict()
            if any(current_values[name] < previous[name] for name in previous):
                raise ValueError(f"trace event {index} decreases a cumulative budget counter")
            previous = current_values
            recovered = current

        after = recovered.to_dict()
        delta = self._delta(before, after)
        if delta["environment_rollouts"] != 1:
            raise ValueError("task trace must charge exactly one environment rollout")
        if delta["evaluation_episodes"] not in (0, 1):
            raise ValueError("task trace may charge at most one evaluation episode")
        if any(
            value != 0
            for name, value in delta.items()
            if name not in {"environment_rollouts", "evaluation_episodes"}
        ):
            raise ValueError("task trace changed counters outside the command-level session scope")
        final_budget = self._snapshot(after, "trace final budget")
        if final_budget.exceeds(self._limits):
            raise ValueError("task trace exceeds a configured run budget limit")

        receipt = {
            "kind": "task",
            "task_id": self._pending["task_id"],
            "trace_path": str(trace_path),
            "trace_sha256": self._sha256(trace_path),
            "before": before,
            "after": after,
            "delta": delta,
        }
        if any(entry.get("task_id") == receipt["task_id"] for entry in self._entries):
            raise ValueError("task_id already exists in run ledger entries")
        self._entries.append(receipt)
        self._budget = final_budget
        self._pending = None
        self._touch_and_write()
        return deepcopy(receipt)

    def verify_trace_receipts(self) -> None:
        """Check that every reconciled task trace still matches its recorded hash."""
        for entry in self._entries:
            if entry["kind"] != "task":
                continue
            path = Path(entry["trace_path"])
            try:
                current_hash = self._sha256(path)
            except OSError as exc:
                raise ValueError(f"could not read reconciled task trace {path}: {exc}") from exc
            if current_hash != entry["trace_sha256"]:
                raise ValueError(f"reconciled task trace hash has changed: {path}")

    def to_dict(self) -> dict:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "run_id": self.run_id,
            "initial_budget": self._initial_budget.to_dict(),
            "budget": self._budget.to_dict(),
            "limits": dict(self._limits),
            "entries": deepcopy(self._entries),
            "pending": None if self._pending is None else deepcopy(self._pending),
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
        }

    def _can_charge(self, **increments: int | float) -> bool:
        candidate = self._copy_budget(self._budget)
        candidate.add(**increments)
        return not candidate.exceeds(self._limits)

    def _touch_and_write(self) -> None:
        self.updated_at_utc = self._now()
        self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(self.to_dict(), stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.path)
            # The file sync makes the new ledger contents durable; syncing its
            # directory makes the atomic rename durable across a host crash.
            directory_fd = os.open(
                self.path.parent,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _path(path: Path) -> Path:
        if not isinstance(path, Path):
            raise TypeError("ledger and trace paths must be pathlib.Path objects")
        return path.resolve(strict=False)

    @staticmethod
    def _copy_budget(budget: ExperimentBudget | None) -> ExperimentBudget:
        if budget is None:
            return ExperimentBudget()
        if not isinstance(budget, ExperimentBudget):
            raise TypeError("budget must be an ExperimentBudget")
        return ExperimentBudget(**budget.to_dict())

    @staticmethod
    def _snapshot(value: object, label: str) -> ExperimentBudget:
        expected_fields = set(ExperimentBudget().to_dict())
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise ValueError(f"{label} has an incomplete or unknown budget schema")
        try:
            return ExperimentBudget(**dict(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} is invalid: {exc}") from exc

    @classmethod
    def _validate_pending(cls, pending: object, budget: ExperimentBudget) -> dict:
        if not isinstance(pending, Mapping) or set(pending) != {"task_id", "trace_path", "budget_before"}:
            raise ValueError("run budget ledger has an invalid pending task")
        if not isinstance(pending["task_id"], str) or not pending["task_id"]:
            raise ValueError("run budget ledger has an invalid pending task_id")
        if not isinstance(pending["trace_path"], str) or not pending["trace_path"]:
            raise ValueError("run budget ledger has an invalid pending trace_path")
        before = cls._snapshot(pending["budget_before"], "pending budget_before")
        if before.to_dict() != budget.to_dict():
            raise ValueError("pending budget_before does not match current run budget")
        return dict(pending)

    @classmethod
    def _validate_entries(
        cls,
        entries: list,
        initial: ExperimentBudget,
        current: ExperimentBudget,
    ) -> None:
        previous = initial.to_dict()
        task_ids: set[str] = set()
        trace_paths: set[str] = set()
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping) or not isinstance(entry.get("kind"), str):
                raise ValueError(f"run ledger entry {index} must be an object with a kind")
            if entry["kind"] not in {"external_charge", "task"}:
                raise ValueError(f"run ledger entry {index} has an unknown kind")
            expected = (
                {"kind", "reason", "before", "after", "delta"}
                if entry["kind"] == "external_charge"
                else {"kind", "task_id", "trace_path", "trace_sha256", "before", "after", "delta"}
            )
            if set(entry) != expected:
                raise ValueError(f"run ledger entry {index} has an incomplete or unknown schema")
            before = cls._snapshot(entry["before"], f"entry {index} before").to_dict()
            after = cls._snapshot(entry["after"], f"entry {index} after").to_dict()
            delta = entry["delta"]
            if not isinstance(delta, Mapping) or set(delta) != set(before):
                raise ValueError(f"run ledger entry {index} has an invalid delta")
            try:
                ExperimentBudget(**dict(delta))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"run ledger entry {index} has an invalid delta: {exc}") from exc
            if before != previous or delta != cls._delta(before, after):
                raise ValueError(f"run ledger entry {index} breaks the budget history chain")
            if entry["kind"] == "external_charge":
                if not isinstance(entry["reason"], str) or not entry["reason"]:
                    raise ValueError(f"run ledger entry {index} has an invalid reason")
            else:
                if delta["environment_rollouts"] != 1 or delta["evaluation_episodes"] not in (0, 1):
                    raise ValueError(f"run ledger entry {index} has an invalid task-session delta")
                if any(
                    value != 0
                    for name, value in delta.items()
                    if name not in {"environment_rollouts", "evaluation_episodes"}
                ):
                    raise ValueError(f"run ledger entry {index} changes unsupported task-session counters")
                task_id = entry["task_id"]
                if not isinstance(task_id, str) or not task_id or task_id in task_ids:
                    raise ValueError(f"run ledger entry {index} has a duplicate or invalid task_id")
                task_ids.add(task_id)
                if not isinstance(entry["trace_path"], str) or not entry["trace_path"]:
                    raise ValueError(f"run ledger entry {index} has an invalid trace path")
                if entry["trace_path"] in trace_paths:
                    raise ValueError(f"run ledger entry {index} duplicates a trace path")
                trace_paths.add(entry["trace_path"])
                if not isinstance(entry["trace_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["trace_sha256"]):
                    raise ValueError(f"run ledger entry {index} has an invalid trace hash")
            previous = after
        if previous != current.to_dict():
            raise ValueError("run ledger current budget does not match its entry history")

    @staticmethod
    def _delta(before: Mapping[str, int | float], after: Mapping[str, int | float]) -> dict:
        if set(before) != set(after):
            raise ValueError("budget snapshots have different schemas")
        return {name: after[name] - before[name] for name in before}

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _now() -> str:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()
