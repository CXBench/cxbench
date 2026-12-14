"""Write the agent-facing insurance rules without the Texas sections.

The insurance tasks are California losses, so the agent context should not include the Texas
Insurance Code sections of data/compliance/insurance_claim_flow_rules.md. The full file stays as
the rule-card source record.

Usage: python3 -I scripts/build_insurance_agent_rules.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/compliance/insurance_claim_flow_rules.md"
OUT = ROOT / "data/compliance/insurance_claim_flow_rules_agent.md"

sections, current = [], []
for line in SRC.read_text(encoding="utf-8").splitlines(keepends=True):
    if line.startswith("## ") and current:
        sections.append(current)
        current = []
    current.append(line)
sections.append(current)
kept = [s for s in sections if not s[0].startswith("## tx-")]
assert len(sections) - len(kept) == 2, "expected exactly two Texas sections"
OUT.write_text("".join("".join(s) for s in kept), encoding="utf-8")
print(OUT.relative_to(ROOT), "sections kept:", len(kept) - 1)
