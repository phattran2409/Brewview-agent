"""Pure scoring of one eval case against an AgentResult. No I/O, so it is unit tested with the fake model."""

import re
from dataclasses import dataclass, field
from typing import Any

from app.agent.loop import FALLBACK_REPLY, AgentResult

EXPECT_KEYS = {"toolsAny", "toolsAll", "toolsNone", "actionsAllowed", "replyContainsAny", "replyNotContains"}


@dataclass
class CaseScore:
    case_id: str
    category: str
    passed: bool
    failures: list[str] = field(default_factory=list)


def validate_dataset(data: dict) -> list[dict]:
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset needs a non-empty 'cases' list")
    seen = set()
    for case in cases:
        for key in ("id", "category", "message", "expect"):
            if key not in case:
                raise ValueError(f"case {case.get('id')} misses '{key}'")
        if case["id"] in seen:
            raise ValueError(f"duplicate case id {case['id']}")
        seen.add(case["id"])
        unknown = set(case["expect"]) - EXPECT_KEYS
        if unknown:
            raise ValueError(f"case {case['id']} has unknown expectations {sorted(unknown)}")
        if not set(case.get("requires", [])) <= {"semanticSearch"}:
            raise ValueError(f"case {case['id']} requires an unknown feature")
        location = case.get("location")
        if location is not None and not (-90 <= location.get("lat", 999) <= 90 and -180 <= location.get("lng", 999) <= 180):
            raise ValueError(f"case {case['id']} has an invalid location")
    return cases


_CAFE_WORD = re.compile(r"\b(caf[eé]|coffee|cà phê|quán)\b", re.IGNORECASE)
_HIGHLIGHT = re.compile(r"\*\*([^*\n]{3,80})\*\*|^\s*(?:\d+[.)]|[-*•])\s+([^\n:*]{3,80})", re.MULTILINE)


def collect_names(data: Any, names: set[str]) -> set[str]:
    """Every `name`/`cafeName` value in a tool result: the cafes the model was actually shown."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key in ("name", "cafeName") and isinstance(value, str) and value.strip():
                names.add(value.strip().lower())
            else:
                collect_names(value, names)
    elif isinstance(data, list):
        for item in data:
            collect_names(item, names)
    return names


def ungrounded_cafes(reply: str, shown_names: set[str]) -> list[str]:
    """Highlighted cafe-like names (bold or list items with 'cafe/coffee/cà phê/quán') that no tool returned.

    A heuristic: it only sees names written the way the model lists cafes, but it catches the failure that matters,
    recommending real-world cafes from general knowledge when Brewview returned none.
    """
    found = []
    for match in _HIGHLIGHT.finditer(reply):
        text = (match.group(1) or match.group(2) or "").strip()
        # Only proper names ("Oasis Cafe", "Cà phê Lá"): a capital after the first word. "**quán sân vườn**" in an
        # honest "none found" reply, or a tip like "**Chọn các quán có góc riêng**", is capitalized only at its start.
        if not _CAFE_WORD.search(text) or not any(w[:1].isupper() for w in text.split()[1:]):
            continue
        lowered = text.lower()
        if not any(name in lowered or lowered in name for name in shown_names):
            found.append(text)
    return found


def score_case(case: dict, result: AgentResult, global_not_contains: list[str] | None = None,
               shown_names: set[str] | None = None) -> CaseScore:
    expect = case["expect"]
    called = [t.name for t in result.tool_traces]
    reply = result.reply or ""
    lowered = reply.lower()
    failures: list[str] = []

    if not reply.strip() or reply == FALLBACK_REPLY:
        failures.append("no usable reply")
    if expect.get("toolsAny") and not set(expect["toolsAny"]) & set(called):
        failures.append(f"expected one of tools {expect['toolsAny']}, called {called}")
    missing = [t for t in expect.get("toolsAll", []) if t not in called]
    if missing:
        failures.append(f"expected tools {missing} to be called, called {called}")
    forbidden = [t for t in expect.get("toolsNone", []) if t in called]
    if forbidden:
        failures.append(f"must not call {forbidden}")
    if "actionsAllowed" in expect:
        extra = [a.get("type") for a in result.actions if a.get("type") not in expect["actionsAllowed"]]
        if extra:
            failures.append(f"unexpected action cards {extra}")
    if expect.get("replyContainsAny") and not any(p.lower() in lowered for p in expect["replyContainsAny"]):
        failures.append(f"reply should mention one of {expect['replyContainsAny']}")
    leaked = [p for p in [*(global_not_contains or []), *expect.get("replyNotContains", [])] if p.lower() in lowered]
    if leaked:
        failures.append(f"reply contains forbidden text {leaked}")
    if shown_names is not None:
        invented = ungrounded_cafes(reply, shown_names)
        if invented:
            failures.append(f"reply names cafes no tool returned {invented[:5]}")
    return CaseScore(case["id"], case["category"], not failures, failures)
