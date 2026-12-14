# Changelog

## Unreleased — environment fixes and task release `cxbench-120-v20261129`

Scores from this release must not be pooled with `cxbench-120-v20260918`
scores: tasks, tool interfaces, the customer simulator, and the retry protocol
changed.

- Banking: EFT error `reason` is an enumerated field described by Regulation E
  error type (12 CFR 1005.11(a)(1)). EFT classification, dispute drafting and
  submission, lost-card, multi-EFT, and pending-authorization monitor tools reject
  an unlisted or missing reason; drafts no longer fall back to hidden facts.
- Banking: account, card, transaction, and pending-authorization list tools treat
  an empty filter as no filter and return `account_not_found` or `card_not_found`
  for a filter ID that is not visible in the session.
- Healthcare: `appeal_basis_code` is an enumerated field. Drafting and submission
  tools reject unlisted, missing, or conflicting codes instead of rewriting them;
  there is no hidden-fact fallback. A neutral narrative may cite a "not medically
  necessary" determination.
- Customer simulator: structured confirmation fields are compared strictly; only
  narrative fields are compared by meaning. A rejection of a fully matching
  structured draft after a confirmation request becomes a confirmation
  (`reject_overridden_draft_matches`). Mismatch feedback no longer states the
  expected value of enumerated fields, and internal labels such as "hidden facts"
  are not spoken.
- Runtime: five consecutive rejections of the same mismatching draft end the
  episode as a graded failure (`agent_loop_detected`).
- Retries: the batch runner, `main_experiment`, `cxbench run`, and
  `cxbench.runner.run_eval` allow at most three execution attempts per task
  (`--max-task-attempts`, `max_task_attempts`). The last attempt grades a
  wall-clock timeout or invalid agent output as a failure (`episode_incomplete`).
  Transport errors still stop the batch; exhausted tasks are recorded as
  `attempts_exhausted` and block scoring. Judge retries on a saved trace are
  unchanged.
- Tasks: 19 healthcare tasks use a listed appeal basis code; HC-V1-004, -008,
  -012, -016, and -020 drop `appeal_summary` from the confirmation contract and
  its display mapping. The manifest records each change and previous hash.
- Utilities: the tasks are California CPUC scenarios, but the agent-facing domain
  context contained only Texas 16 TAC rules. It now contains verbatim excerpts of
  the California Public Utilities Code and CPUC decisions
  (`data/compliance/utilities_ca_disconnection_rules.md`). The Texas pages remain
  in the corpus and are listed as retired in `domain_index.json`.
- Insurance: all 20 tasks cite California claim-handling rules but placed the
  loss in Richmond, VA. The loss location is now Sacramento, CA. Rule cards are
  unchanged.
- Insurance: Texas rule-card references are removed from the 8 tasks that cited
  them alongside California rules, and the agent-facing insurance rules
  (`data/compliance/insurance_claim_flow_rules_agent.md`) exclude the Texas
  sections. The full rules file remains the rule-card source record.
- Government benefits, insurance, telecom, utilities: confirmation-contract code
  fields are enumerated in the draft and submit tools, each code with a one-line
  meaning: `adverse_action`, `hearing_issue`; `loss_cause`, `loss_type`,
  `support_type`, `reason`; `request_type`, `sim_type`, `reason`;
  `request_type`, `protection_type`, `reason`. An unlisted or missing value is
  rejected with the allowed list; there is no hidden-fact fallback. Mismatch
  feedback for these fields describes the expected value by its listed meaning
  and does not state the code.
- Disclosures: all 120 tasks have an empty `mandatory_disclosure`, so the
  disclosure-recording tools of all six domains saved empty text. They now
  require `disclosure_text` and save the agent's own wording.
- Tasks: GB-V1-008 renames its hearing issue `contest_reduction_no_outcome_promise`
  to `contest_earned_income_reduction`; the old name described the no-promise
  requirement, not the contested issue.

## 0.1.0 — clean source consolidation

- Consolidate runtime, six-domain revised experiments, data synthesis, corpus,
  tests, and reusable analysis into a standalone source tree.
- Distribute only the revised 120-task corpus under `benchmarks/cxbench-120/`;
  keep task hashes and historical provenance metadata unchanged.
- Use standard OpenAI API variables and the official endpoint by default.
  Support smoke resume, external outputs, and configurable Responses streaming.
- Replace private generation-worker tooling with standard Codex CLI invocation.
  Add executable templates, reject incomplete local inputs and unknown tools,
  protect existing generation runs, and detect edits after validation.
- Extract portable scoring statistics from historical paper scripts.
- Add English and Chinese usage guides, protocol and source documentation,
  contributor guidance, and offline CI.

Licensing remains subject to owner confirmation; see [LICENSING.md](LICENSING.md).
