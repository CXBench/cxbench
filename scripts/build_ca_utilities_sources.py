"""Write data/compliance/utilities_ca_disconnection_rules.md from verified California sources.

Input: a JSON file with one entry per utilities rule card (card_id, topic, citations, urls,
excerpts), gathered 2026-11-26 from the California Public Utilities Code and CPUC decisions.
The agent-facing utilities domain context uses this file instead of Texas rules, because the
utilities tasks are California scenarios (jurisdiction us_ca_cpuc).

Usage: python3 -I scripts/build_ca_utilities_sources.py <cpuc_sources.json>
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/compliance/utilities_ca_disconnection_rules.md"

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
lines = [
    "# California Residential Utility Disconnection Rules (source excerpts)",
    "",
    "Verbatim excerpts from the California Public Utilities Code and California Public Utilities",
    f"Commission (CPUC) decisions, retrieved {data['retrieved']}. Public Utilities Code text was read from",
    "a public mirror of the official code (leginfo.legislature.ca.gov links are given). These excerpts",
    "are source material for the benchmark's utilities tasks, not legal advice. Task rule ids follow.",
]
for card in data["cards"]:
    lines += ["", f"## {card['card_id']}", "", f"Topic: {card['topic']}", "", "Sources:"]
    lines += [f"- {citation}" for citation in card["citations"]]
    lines += ["", "Official links:"]
    lines += [f"- {url}" for url in card["urls"]]
    lines += ["", "Excerpts:"]
    lines += [
        f"> {excerpt}"
        if "\n" not in excerpt
        else "\n".join(f"> {part}" for part in excerpt.splitlines())
        for excerpt in card["excerpts"]
    ]
    lines = (
        lines[: -len(card["excerpts"])]
        + sum(([x, ""] for x in lines[-len(card["excerpts"]) :]), [])[:-1]
    )
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUT.relative_to(ROOT), OUT.stat().st_size, "bytes")
