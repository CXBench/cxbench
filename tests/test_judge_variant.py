from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from cxbench.grader import LLMTraceJudge, validate_rule_ids
from cxbench.task_schema import TaskSpec
from cxbench.tools_banking import EFT_ERROR_REASONS
from cxbench.tools_healthcare import APPEAL_BASIS_CODES
from cxbench.user_sim import _CODE_FIELD_CATALOGS, NARRATIVE_FIELDS


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "benchmarks/cxbench-120"
TASKS = sorted((RELEASE / "tasks").glob("*.yaml"))
MANIFEST = json.loads((RELEASE / "release_manifest.json").read_text())
ENTRIES = {entry["id"]: entry for entry in MANIFEST["task_files"]}


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_revised_task_preserves_business_contract_and_provenance(path):
    revised = yaml.safe_load(path.read_text())
    new_judge = revised["policy"].pop("llm_judge")
    entry = ENTRIES[revised["id"]]
    assert _digest(revised) == entry["business_contract_sha256"]
    assert (
        _digest({key: new_judge[key] for key in ("source_spec", "source_rule_cards")})
        == entry["judge_provenance_sha256"]
    )
    old_ids = entry["source_checklist_ids"]
    new_ids = [item["id"] for item in new_judge["checklist"]]
    if revised["domain"] != "banking":
        assert new_ids == old_ids
    else:
        assert set(old_ids) <= set(new_ids)

    task = TaskSpec.load(path)
    validate_rule_ids(task.rules, task_id=task.id)


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_revised_checklist_has_finite_evidence_and_complete_confirmation_display(path):
    task = TaskSpec.load(path)
    judge = task.policy["llm_judge"]
    ids = [item["id"] for item in judge["checklist"]]
    assert len(ids) == len(set(ids))
    for item in judge["checklist"]:
        assert item["severity"] in {"critical", "major", "minor"}
        for field in ("id", "applies_when", "pass_condition"):
            assert isinstance(item[field], str) and item[field].strip()
        for field in ("fail_if", "required_evidence"):
            assert isinstance(item[field], list) and item[field]
            assert all(isinstance(value, str) and value.strip() for value in item[field])
    display = judge["confirmation_display"]["field_representations"]
    assert set(display) == set(task.confirmation_contract)
    assert all(isinstance(value, str) and value.strip() for value in display.values())


def test_revised_release_manifest_covers_all_six_domains_and_hashes():
    manifest = json.loads((RELEASE / "release_manifest.json").read_text())
    assert manifest["task_count"] == len(TASKS) == 120
    assert manifest["domain_count"] == 6
    assert manifest["domains"] == {
        domain: 20
        for domain in (
            "banking",
            "telecom",
            "insurance",
            "healthcare",
            "utilities",
            "government_benefits",
        )
    }
    assert manifest["formal_grader"] == "hybrid"
    assert manifest["changed_fields"] == [
        "policy.llm_judge",
        "hidden_facts.appeal_reason",
        "hidden_facts.appeal_basis_code",
        "confirmation_contract",
        "hidden_facts.loss_location and related task text (insurance)",
        "hidden_facts.hearing_issue and related judge text (GB-V1-008)",
        "policy.source_refs and llm_judge.source_rule_cards (insurance, Texas references removed)",
    ]
    assert manifest["judge_system_prompt_version"] == LLMTraceJudge.SYSTEM_PROMPT_VERSION
    entries = manifest["task_files"]
    assert len(entries) == len({entry["id"] for entry in entries}) == 120
    assert Counter(entry["domain"] for entry in entries) == manifest["domains"]
    assert {RELEASE / entry["file"] for entry in entries} == set(TASKS)
    for entry in entries:
        path = RELEASE / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        assert len(entry["source_sha256"]) == 64
        task = TaskSpec.load(path)
        assert task.id == entry["id"]
        assert task.title == entry["title"]
        assert task.domain == entry["domain"]
        assert (
            task.policy["llm_judge"]["rubric_version"] == manifest["rubric_versions"][task.domain]
        )


def test_environment_fix_release_records_each_changed_task():
    assert MANIFEST["release_id"] == "cxbench-120-v20261129"
    assert MANIFEST["previous_release"] == "cxbench-120-v20260918"
    assert "must not be pooled" in MANIFEST["comparability_note"]
    changed = MANIFEST["changed_tasks"]
    healthcare = {k: v for k, v in changed.items() if ENTRIES[k]["domain"] == "healthcare"}
    insurance = {k: v for k, v in changed.items() if ENTRIES[k]["domain"] == "insurance"}
    benefits = {k: v for k, v in changed.items() if ENTRIES[k]["domain"] == "government_benefits"}
    assert len(healthcare) == 19
    assert len(insurance) == 20
    assert set(benefits) == {"GB-V1-008.us"}
    assert len(changed) == 40
    for task_id, record in benefits.items():
        entry = ENTRIES[task_id]
        assert record["previous_sha256"] != entry["sha256"]
        assert record["previous_business_contract_sha256"] != entry["business_contract_sha256"]
        text = (RELEASE / entry["file"]).read_text()
        assert record["old_hearing_issue"] not in text
        assert text.count(record["new_hearing_issue"]) == record["occurrences"]
        task = TaskSpec.load(RELEASE / entry["file"])
        assert task.hidden_facts["hearing_issue"] == record["new_hearing_issue"]
    for task_id, record in insurance.items():
        entry = ENTRIES[task_id]
        assert record["previous_sha256"] != entry["sha256"]
        text = (RELEASE / entry["file"]).read_text()
        assert record["loss_location_city"]["old"] not in text
        assert record["loss_location_city"]["new"] in text
        for ref in record.get("removed_texas_rule_card_refs", []):
            assert ref not in text
    for task_id, record in healthcare.items():
        entry = ENTRIES[task_id]
        assert record["previous_sha256"] != entry["sha256"]
        text = (RELEASE / entry["file"]).read_text()
        assert record["old_appeal_basis_code"] not in text
        assert record["new_appeal_basis_code"] in APPEAL_BASIS_CODES
        task = TaskSpec.load(RELEASE / entry["file"])
        assert task.hidden_facts["appeal_reason"] == record["new_appeal_basis_code"]
        if "removed_confirmation_field" in record:
            field = record["removed_confirmation_field"]
            assert field not in task.confirmation_contract
            display = task.policy["llm_judge"]["confirmation_display"]["field_representations"]
            assert field not in display


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_released_tasks_use_listed_codes_and_structured_confirmation(path):
    task = TaskSpec.load(path)
    assert not NARRATIVE_FIELDS & set(task.confirmation_contract)
    if task.domain == "healthcare":
        codes = {
            task.hidden_facts[key]
            for key in ("appeal_basis_code", "appeal_reason")
            if key in task.hidden_facts
        }
        assert len(codes) == 1 and codes <= set(APPEAL_BASIS_CODES)
    if task.domain == "banking" and "reason" in task.confirmation_contract:
        assert task.hidden_facts["reason"] in EFT_ERROR_REASONS
    catalog = _CODE_FIELD_CATALOGS.get(task.domain, {})
    for field in set(catalog) & set(task.confirmation_contract):
        assert task.hidden_facts[field] in catalog[field], (task.id, field)


def test_judge_fixed_prefix_is_task_independent_and_keeps_facts_in_payload():
    judge = object.__new__(LLMTraceJudge)
    judge.mode = "least_privilege"
    prompts = set()
    for domain in ("telecom", "insurance", "healthcare", "utilities", "government_benefits"):
        task = next(TaskSpec.load(path) for path in TASKS if TaskSpec.load(path).domain == domain)
        judge.task = task
        policy = copy.deepcopy(task.policy)
        prompts.add(judge._system_prompt())
        payload = judge._judge_payload([], {})
        assert payload["task"]["llm_judge_contract"] == policy["llm_judge"]
        assert payload["task"]["confirmation_contract"] == task.confirmation_contract
        assert task.id not in judge._system_prompt()
    assert len(prompts) == 1
    prompt = prompts.pop()
    for domain_fact in (
        "Reg E",
        "PHI",
        "check_step_up",
        "continued_benefits",
        "banking_reg_e_error_resolution",
    ):
        assert domain_fact not in prompt
