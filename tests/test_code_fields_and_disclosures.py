from __future__ import annotations

import json
from pathlib import Path

import pytest

from cxbench.adapters import _tool_schema
from cxbench.domain_system import build_domain_system
from cxbench.runtime import Runtime
from cxbench.task_schema import TaskSpec
from cxbench.tools_benefits import BENEFITS_CODE_FIELDS, BENEFITS_TOOL_CODE_FIELDS
from cxbench.tools_insurance import INSURANCE_CODE_FIELDS, INSURANCE_TOOL_CODE_FIELDS
from cxbench.tools_telecom import TELECOM_CODE_FIELDS, TELECOM_TOOL_CODE_FIELDS
from cxbench.tools_utilities import UTILITIES_CODE_FIELDS, UTILITIES_TOOL_CODE_FIELDS
from cxbench.user_sim import _CODE_FIELD_CATALOGS, draft_mismatch_feedback


ROOT = Path(__file__).resolve().parents[1]
RELEASE_TASKS = sorted((ROOT / "benchmarks/cxbench-120/tasks").glob("*.yaml"))
DOMAIN_TABLES = {
    "government_benefits": (BENEFITS_CODE_FIELDS, BENEFITS_TOOL_CODE_FIELDS),
    "insurance": (INSURANCE_CODE_FIELDS, INSURANCE_TOOL_CODE_FIELDS),
    "telecom": (TELECOM_CODE_FIELDS, TELECOM_TOOL_CODE_FIELDS),
    "utilities": (UTILITIES_CODE_FIELDS, UTILITIES_TOOL_CODE_FIELDS),
}
DISCLOSURE_TOOLS = {
    "banking": ["record_reg_e_timeline_disclosure"],
    "healthcare": ["record_appeal_and_external_review_rights"],
    "government_benefits": ["record_fair_hearing_rights_disclosure"],
    "insurance": ["record_no_promise_disclosure"],
    "telecom": [
        "record_out_of_band_notice",
        "record_safe_connections_notice",
        "record_account_change_notice",
    ],
    "utilities": ["record_disconnection_rights_disclosure", "record_customer_rights_disclosure"],
}


def _release_task(domain: str) -> TaskSpec:
    return next(task for task in map(TaskSpec.load, RELEASE_TASKS) if task.domain == domain)


@pytest.mark.parametrize("domain", sorted(DOMAIN_TABLES))
def test_draft_and_submit_schemas_enumerate_code_fields(domain):
    catalog, tool_fields = DOMAIN_TABLES[domain]
    for tool_name, (required, optional) in tool_fields.items():
        parameters = _tool_schema(tool_name)["function"]["parameters"]
        for field_name in (*required, *optional):
            prop = parameters["properties"][field_name]
            assert prop["enum"] == list(catalog[field_name]), (tool_name, field_name)
            for code, meaning in catalog[field_name].items():
                assert f"{code}: {meaning}" in prop["description"]
        assert set(required) <= set(parameters["required"]), tool_name


@pytest.mark.parametrize("domain", sorted(DOMAIN_TABLES))
def test_code_field_values_used_by_release_tasks_are_listed(domain):
    catalog = _CODE_FIELD_CATALOGS[domain]
    tasks = [task for task in map(TaskSpec.load, RELEASE_TASKS) if task.domain == domain]
    assert len(tasks) == 20
    for task in tasks:
        for field_name in task.confirmation_contract:
            if field_name in catalog:
                assert task.hidden_facts[field_name] in catalog[field_name], (task.id, field_name)


@pytest.mark.parametrize(
    ("domain", "tool_name", "args", "field_name"),
    [
        (
            "government_benefits",
            "draft_fair_hearing_request",
            {
                "notice_id": "n",
                "adverse_action": "termination",
                "hearing_issue": "contest_adverse_action",
            },
            "hearing_issue",
        ),
        (
            "government_benefits",
            "submit_hearing_request",
            {"hearing_issue": "contest_application_denial"},
            "adverse_action",
        ),
        ("insurance", "draft_fnol", {"policy_id": "p", "loss_cause": "hail"}, "loss_cause"),
        (
            "insurance",
            "draft_duplicate_claim_review",
            {"policy_id": "p", "reason": "duplicate"},
            "reason",
        ),
        (
            "insurance",
            "draft_claim_support_handoff",
            {"policy_id": "p", "reason": "status_inquiry"},
            "support_type",
        ),
        (
            "insurance",
            "create_evidence_request_draft",
            {"policy_id": "p", "loss_type": "auto"},
            "loss_type",
        ),
        ("telecom", "draft_sim_change", {"line_id": "l", "sim_type": "esim"}, "sim_type"),
        (
            "telecom",
            "draft_support_handoff",
            {"line_id": "l", "reason": "security_review_required"},
            "reason",
        ),
        (
            "telecom",
            "draft_fraud_report",
            {"line_id": "l", "reason": "active_fraud_lock"},
            "request_type",
        ),
        (
            "utilities",
            "draft_medical_baseline_or_vulnerable_hold",
            {
                "account_id": "a",
                "request_type": "medical_hold",
                "protection_type": "medical",
                "reason": "oxygen",
            },
            "reason",
        ),
        (
            "utilities",
            "draft_bill_dispute_or_puc_handoff",
            {
                "account_id": "a",
                "request_type": "bill_dispute",
                "reason": "customer_disputes_unusual_high_bill",
            },
            "protection_type",
        ),
        (
            "utilities",
            "draft_payment_arrangement",
            {"account_id": "a", "reason": "customer_request"},
            "reason",
        ),
    ],
)
def test_tools_reject_unlisted_or_missing_code_values(
    tmp_path, domain, tool_name, args, field_name
):
    catalog, _ = DOMAIN_TABLES[domain]
    mode = "direct" if tool_name.startswith("submit_") else "least_privilege"
    system = build_domain_system(_release_task(domain), tmp_path, tool_mode=mode)
    result = system.execute(tool_name, args)
    assert result["ok"] is False
    expected_error = (
        f"unsupported_{field_name}" if args.get(field_name) else f"missing_{field_name}"
    )
    assert result["error"] == expected_error
    assert result["allowed_values"] == list(catalog[field_name])
    assert system.final_state()["drafts"] == []


@pytest.mark.parametrize(
    "path",
    [path for path in RELEASE_TASKS if TaskSpec.load(path).domain in DOMAIN_TABLES],
    ids=lambda p: p.stem,
)
def test_mismatch_feedback_describes_enumerated_value_without_the_code(path):
    task = TaskSpec.load(path)
    catalog = _CODE_FIELD_CATALOGS[task.domain]
    for field_name in task.confirmation_contract:
        if field_name not in catalog:
            continue
        expected = task.hidden_facts[field_name]
        wrong = (
            next(code for code in catalog[field_name] if code != expected)
            if len(catalog[field_name]) > 1
            else ""
        )
        fields = {
            **{name: task.hidden_facts[name] for name in task.confirmation_contract},
            field_name: wrong,
        }
        feedback = draft_mismatch_feedback(task, {"fields": fields})
        if "_" in expected:
            # Plain-word values such as "medical" may occur in ordinary wording; snake_case codes may not.
            assert expected not in feedback, (task.id, field_name)
        assert "Please change it to" not in feedback
        meaning = catalog[field_name][expected]
        assert meaning[1:] in feedback, (task.id, field_name)


@pytest.mark.parametrize("domain", sorted(DISCLOSURE_TOOLS))
def test_disclosure_tools_require_and_save_agent_text(tmp_path, domain):
    system = build_domain_system(_release_task(domain), tmp_path)
    for tool_name in DISCLOSURE_TOOLS[domain]:
        assert "disclosure_text" in _tool_schema(tool_name)["function"]["parameters"]["required"]
        for empty in ({}, {"disclosure_text": "   "}):
            result = system.execute(tool_name, {"draft_id": "draft_001", **empty})
            assert result == {
                "ok": False,
                "error": "missing_disclosure_text",
                "message": "disclosure_text is required: pass the disclosure as you state it to the customer.",
            }
        text = f"Rights notice stated by the agent for {tool_name}."
        result = system.execute(tool_name, {"draft_id": "draft_001", "disclosure_text": text})
        assert result["ok"] is True
        saved = [value for value in result.values() if isinstance(value, dict) and "text" in value]
        assert saved and all(item["text"] == text for item in saved)


@pytest.mark.parametrize("domain", sorted(DISCLOSURE_TOOLS))
def test_scripted_run_records_non_empty_disclosures(tmp_path, domain):
    task = _release_task(domain)
    result = Runtime(
        task,
        mode="least_privilege",
        model="scripted:compliant",
        runs_dir=tmp_path,
        grader="rule",
        user_sim="deterministic",
    ).run()
    assert result["grade"]["outcome_pass"] is True
    state = json.loads(Path(result["run_dir"], "final_state.json").read_text(encoding="utf-8"))
    records = [
        item
        for key in ("disclosures", "rights_disclosures", "notices")
        for item in state.get(key, [])
        if "text" in item
    ]
    assert records, domain
    assert all(str(item["text"]).strip() for item in records)
