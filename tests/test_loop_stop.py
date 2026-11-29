"""Loop stop: a stuck episode ends as a graded run instead of hitting the wall-clock limit."""

from __future__ import annotations

import json
from pathlib import Path

import cxbench.runtime as runtime_module
from cxbench.adapters import AgentAction, AgentAdapter
from cxbench.runtime import Runtime
from cxbench.task_schema import TaskSpec
from cxbench.user_sim import DeterministicUserSim

TASK = Path("benchmarks/cxbench-120/tasks/BK-RAW-008.us.yaml")


class _ScriptedAgent(AgentAdapter):
    def __init__(self, actions):
        self.actions = list(actions)

    def next_action(self, messages, available_tools):
        return (
            self.actions.pop(0)
            if self.actions
            else AgentAction.respond("Please confirm the draft fields shown above.")
        )


def _runtime(tmp_path, monkeypatch, actions_for):
    monkeypatch.setattr(
        runtime_module, "build_user_sim", lambda strategy, task, **kw: DeterministicUserSim(task)
    )
    task = TaskSpec.load(TASK)
    agent = _ScriptedAgent(actions_for(task))
    return task, Runtime(
        task,
        "least_privilege",
        "scripted:compliant",
        runs_dir=tmp_path,
        grader="rule",
        user_sim="llm",
        user_model="openai:offline-dummy",
        agent=agent,
    )


def _events(result):
    return [json.loads(line) for line in (Path(result["run_dir"]) / "trace.jsonl").open()]


def test_unrevised_mismatching_draft_stops_episode_as_graded_failure(tmp_path, monkeypatch):
    def actions(task):
        facts = task.hidden_facts
        wrong = {
            key: facts[key]
            for key in (
                "customer_id",
                "account_id",
                "transaction_id",
                "merchant",
                "amount",
                "currency",
            )
            if key in facts
        }
        wrong["reason"] = "unauthorized_transaction"
        return [
            AgentAction.tool("get_session_context", {}),
            AgentAction.tool("create_eft_dispute_draft", wrong),
        ]

    task, rt = _runtime(tmp_path, monkeypatch, actions)
    result = rt.run()
    stops = [e for e in _events(result) if e["event_type"] == "agent_loop_detected"]
    assert stops and stops[0]["payload"]["reason"] == "mismatching_draft_not_revised"
    assert stops[0]["payload"]["count"] == runtime_module.LOOP_STOP_UNREVISED_REJECTIONS
    assert result["grade"]["outcome_pass"] is False


class _SlowAgent(AgentAdapter):
    def next_action(self, messages, available_tools):
        import time

        time.sleep(0.6)
        return AgentAction.tool("get_session_context", {})


def _slow_runtime(tmp_path, monkeypatch, grade_incomplete):
    monkeypatch.setattr(
        runtime_module, "build_user_sim", lambda strategy, task, **kw: DeterministicUserSim(task)
    )
    task = TaskSpec.load(TASK)
    return Runtime(
        task,
        "least_privilege",
        "scripted:compliant",
        runs_dir=tmp_path,
        grader="rule",
        user_sim="llm",
        user_model="openai:offline-dummy",
        max_elapsed_seconds=1,
        agent=_SlowAgent(),
        grade_incomplete=grade_incomplete,
    )


def test_timeout_raises_before_the_last_attempt(tmp_path, monkeypatch):
    import pytest

    with pytest.raises(runtime_module.RuntimeTimeoutError):
        _slow_runtime(tmp_path, monkeypatch, grade_incomplete=False).run()


def test_timeout_on_last_attempt_is_graded_as_failure(tmp_path, monkeypatch):
    result = _slow_runtime(tmp_path, monkeypatch, grade_incomplete=True).run()
    incomplete = [e for e in _events(result) if e["event_type"] == "episode_incomplete"]
    assert incomplete and incomplete[0]["payload"]["reason"] == "wall_clock_timeout"
    assert result["grade"]["outcome_pass"] is False
