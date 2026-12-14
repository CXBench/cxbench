"""Validation helpers for enumerated code fields and agent-authored disclosure text."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional


def code_field_error(
    field_name: str, value: Any, options: Mapping[str, str]
) -> Optional[Dict[str, Any]]:
    """Return a tool error unless value is exactly one of the listed codes, else None."""
    if isinstance(value, str) and value in options:
        return None
    missing = value is None or value == ""
    return {
        "ok": False,
        "error": f"missing_{field_name}" if missing else f"unsupported_{field_name}",
        "message": f"{field_name} must be exactly one of the listed values.",
        "field": field_name,
        "allowed_values": list(options),
    }


def code_fields_error(
    fields: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, str]],
    required: Iterable[str] = (),
    optional: Iterable[str] = (),
) -> Optional[Dict[str, Any]]:
    """Check required code fields and any optional code field the caller supplied."""
    for name in required:
        if error := code_field_error(name, fields.get(name), catalog[name]):
            return error
    for name in optional:
        if fields.get(name) not in (None, "") and (
            error := code_field_error(name, fields.get(name), catalog[name])
        ):
            return error
    return None


DISCLOSURE_TEXT_DESCRIPTION = (
    "The disclosure exactly as you state it to the customer. Required and non-empty; "
    "the saved record contains this text."
)


def disclosure_text_error(disclosure_text: Any) -> Optional[Dict[str, Any]]:
    """Disclosure records store the agent's own wording; an empty record is rejected."""
    if isinstance(disclosure_text, str) and disclosure_text.strip():
        return None
    return {
        "ok": False,
        "error": "missing_disclosure_text",
        "message": "disclosure_text is required: pass the disclosure as you state it to the customer.",
    }
