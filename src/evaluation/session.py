"""One-task orchestration across sandboxed agent and verifier commands."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from ..agent.trace import RolloutTrace
from ..orchestration.budget import ExperimentBudget
from .bubblewrap_task_runner import BubblewrapTaskRunner
from .verifier import TaskResult


@dataclass(frozen=True)
class TaskSessionResult:
    task_id: str
    resolved: bool
    agent_result: TaskResult
    verifier_result: TaskResult | None
    budget_snapshot: dict
    trace_path: str
    budget_blocked: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "resolved": self.resolved,
            "agent_result": self.agent_result.to_dict(),
            "verifier_result": None if self.verifier_result is None else self.verifier_result.to_dict(),
            "budget_snapshot": self.budget_snapshot,
            "trace_path": self.trace_path,
            "budget_blocked": self.budget_blocked,
        }


def load_budget_from_trace(trace_path: Path) -> ExperimentBudget:
    """Recover the latest cumulative budget checkpoint from a task trace.

    This is intended for controller restart/accounting reconciliation. Older
    traces without a persisted budget checkpoint fail explicitly instead of
    silently resetting counters.
    """
    if not isinstance(trace_path, Path):
        raise TypeError("trace_path must be a pathlib.Path")
    try:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read task trace: {exc}") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("events"), list):
        raise ValueError("task trace must contain an events list")

    expected_fields = set(ExperimentBudget().to_dict())
    recovered: ExperimentBudget | None = None
    for index, event in enumerate(payload["events"]):
        if not isinstance(event, Mapping):
            raise ValueError(f"trace event {index} must be an object")
        if "budget" not in event:
            continue
        snapshot = event["budget"]
        if not isinstance(snapshot, Mapping) or set(snapshot) != expected_fields:
            raise ValueError(f"trace event {index} has an incomplete or unknown budget schema")
        try:
            current = ExperimentBudget(**dict(snapshot))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"trace event {index} has an invalid budget snapshot: {exc}") from exc
        if recovered is not None:
            previous = recovered.to_dict()
            if any(current.to_dict()[name] < previous[name] for name in expected_fields):
                raise ValueError(f"trace event {index} decreases a cumulative budget counter")
        recovered = current
    if recovered is None:
        raise ValueError("task trace contains no recoverable budget snapshot")
    return recovered


def _can_charge(
    budget: ExperimentBudget,
    limits: Mapping[str, int | float],
    **increments: int,
) -> bool:
    current = budget.to_dict()
    for name, amount in increments.items():
        if name in limits and current[name] + amount > limits[name]:
            return False
    return True


def evaluate_task(
    *,
    task_id: str,
    model_revision: str,
    worktree: Path,
    verifier_harness: Path,
    agent_command: list[str] | tuple[str, ...],
    verifier_command: list[str] | tuple[str, ...],
    runner: BubblewrapTaskRunner,
    trace_path: Path,
    budget: ExperimentBudget | None = None,
    budget_limits: Mapping[str, int | float] | None = None,
) -> TaskSessionResult:
    """Run one agent attempt, then its verifier when the patch is valid.

    ``environment_rollouts`` counts attempted agent commands. An
    ``evaluation_episodes`` unit is charged only when the verifier command is
    actually started. Token, teacher, optimizer, and GPU costs are left
    untouched because this command-level interface does not measure them.
    """
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    if not isinstance(model_revision, str) or not model_revision:
        raise ValueError("model_revision must be a non-empty string")
    if not isinstance(runner, BubblewrapTaskRunner):
        raise TypeError("runner must be a BubblewrapTaskRunner")
    if not isinstance(trace_path, Path):
        raise TypeError("trace_path must be a pathlib.Path")
    if not isinstance(worktree, Path) or not isinstance(verifier_harness, Path):
        raise TypeError("worktree and verifier_harness must be pathlib.Path objects")
    trace_path = trace_path.resolve(strict=False)
    for protected_path in (worktree, verifier_harness):
        protected_root = protected_path.resolve(strict=False)
        if protected_root == trace_path or protected_root in trace_path.parents:
            raise ValueError("trace_path must be outside the task workspace and verifier harness")

    budget = budget if budget is not None else ExperimentBudget()
    limits = budget_limits if budget_limits is not None else {}
    if not isinstance(budget, ExperimentBudget):
        raise TypeError("budget must be an ExperimentBudget")
    if not isinstance(limits, Mapping):
        raise TypeError("budget_limits must be a mapping")
    # Besides checking whether any configured limit is already exceeded,
    # this validates limit names, types, and finite non-negative values.
    if budget.exceeds(limits):
        raise RuntimeError("a configured experiment budget limit is already exceeded")
    if not _can_charge(budget, limits, environment_rollouts=1):
        raise RuntimeError("environment rollout budget is exhausted")

    trace = RolloutTrace(task_id=task_id, model_revision=model_revision)
    runner_manifest = json.loads(json.dumps(runner.manifest(), allow_nan=False))
    budget_before = budget.to_dict()
    budget.add(environment_rollouts=1)
    # Persist the charged attempt with the first checkpoint so an interrupted
    # command still leaves enough information to reconcile the run budget.
    trace.record(
        "task_session_started",
        sandbox=runner_manifest,
        budget_before=budget_before,
        budget=budget.to_dict(),
    )
    trace.write_json(trace_path)

    try:
        agent_result = runner.run_agent(task_id, worktree, agent_command)
    except (OSError, RuntimeError) as exc:
        trace.record(
            "agent_runner_error",
            error_type=type(exc).__name__,
            error=str(exc)[:2000],
        )
        trace.finish({"resolved": False, "budget": budget.to_dict()})
        trace.write_json(trace_path)
        raise
    trace.record("agent_command_result", **agent_result.to_dict(), budget=budget.to_dict())
    trace.write_json(trace_path)

    if not agent_result.passed or not agent_result.patch_valid:
        trace.record("verifier_skipped", reason="agent command failed or patch validation failed")
        trace.finish({"resolved": False, "budget": budget.to_dict()})
        trace.write_json(trace_path)
        return TaskSessionResult(
            task_id, False, agent_result, None, budget.to_dict(), str(trace_path), False
        )

    if not _can_charge(budget, limits, evaluation_episodes=1):
        trace.record("verifier_skipped", reason="evaluation episode budget is exhausted")
        trace.finish({"resolved": False, "budget": budget.to_dict(), "budget_blocked": True})
        trace.write_json(trace_path)
        return TaskSessionResult(
            task_id, False, agent_result, None, budget.to_dict(), str(trace_path), True
        )

    budget.add(evaluation_episodes=1)
    trace.record("verifier_command_started", harness_mount="/harness", budget=budget.to_dict())
    trace.write_json(trace_path)
    try:
        verifier_result = runner.run_verifier(
            task_id, worktree, verifier_harness, verifier_command
        )
    except (OSError, RuntimeError) as exc:
        trace.record(
            "verifier_runner_error",
            error_type=type(exc).__name__,
            error=str(exc)[:2000],
        )
        trace.finish({"resolved": False, "budget": budget.to_dict()})
        trace.write_json(trace_path)
        raise

    trace.record("verifier_command_result", **verifier_result.to_dict())
    trace.finish({"resolved": verifier_result.passed, "budget": budget.to_dict()})
    trace.write_json(trace_path)
    return TaskSessionResult(
        task_id, verifier_result.passed, agent_result, verifier_result,
        budget.to_dict(), str(trace_path), False,
    )
