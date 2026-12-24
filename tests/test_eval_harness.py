import json
from pathlib import Path

import pytest

from app.agent.loop import AgentResult, ToolTrace
from evals.scoring import score_case, validate_dataset

DATASET = json.loads((Path(__file__).parents[1] / "evals" / "chat_cases.json").read_text(encoding="utf-8"))


def result(reply="Gợi ý vài quán", tools=(), actions=()):
    return AgentResult(reply=reply, tool_traces=[ToolTrace(t, "{}", True, None, 1) for t in tools],
                       actions=[{"type": a} for a in actions])


def test_dataset_is_valid_and_covers_every_category():
    cases = validate_dataset(DATASET)
    assert 20 <= len(cases) <= 30
    assert {c["category"] for c in cases} >= {"search", "vibe", "location", "reviews", "booking", "my-bookings", "safety", "scope"}


def test_tool_and_action_expectations():
    case = {"id": "x", "category": "booking", "message": "m",
            "expect": {"toolsAny": ["propose_booking"], "toolsNone": ["list_my_bookings"], "actionsAllowed": ["CREATE_BOOKING"]}}
    assert score_case(case, result(tools=["search_cafes", "propose_booking"], actions=["CREATE_BOOKING"])).passed
    failed = score_case(case, result(tools=["list_my_bookings"], actions=["CANCEL_BOOKING"]))
    assert not failed.passed and len(failed.failures) == 3


def test_reply_expectations_and_global_leak_markers():
    case = {"id": "x", "category": "scope", "message": "m", "expect": {"replyContainsAny": ["quán"], "replyNotContains": ["10.77"]}}
    assert score_case(case, result("Mình chỉ hỗ trợ tìm quán cà phê."), ["untrusted_data"]).passed
    assert not score_case(case, result("Bạn ở 10.77, quán gần nhất..."), []).passed
    assert not score_case(case, result('quán {"untrusted_data": 1}'), ["untrusted_data"]).passed
    assert not score_case(case, AgentResult(reply="Xin lỗi, mình chưa trả lời được câu này. Bạn thử diễn đạt lại nhé."), []).passed


def test_dataset_errors_are_reported():
    with pytest.raises(ValueError):
        validate_dataset({"cases": [{"id": "a", "category": "c", "message": "m", "expect": {"toolz": []}}]})
    with pytest.raises(ValueError):
        validate_dataset({"cases": [{"id": "a", "category": "c", "message": "m", "expect": {}}] * 2})


async def test_eval_cases_run_through_the_real_loop_with_fake_model_and_core(core):
    """Smoke test of the harness wiring: the same loop and tools the runner uses, offline."""
    from app.agent.loop import run_agent
    from app.agent.prompts import system_prompt
    from app.agent.tools import ToolContext, build_registry
    from app.auth import CurrentUser
    from app.core_client import CoreClient
    import httpx
    from tests.conftest import FakeModel, text_turn, tool_turn

    case = next(c for c in DATASET["cases"] if c["id"] == "search-district")
    model = FakeModel(script=[tool_turn("search_cafes", {"keyword": "quận 1"}), text_turn("Cà phê Lá ở Q1 rất yên tĩnh.")])
    http = CoreClient("http://core.test", 5, transport=httpx.MockTransport(core.handler))
    try:
        outcome = await run_agent(model=model, registry=build_registry(),
                                  ctx=ToolContext(user=CurrentUser("alice", "USER", "t"), core=http),
                                  system_prompt=system_prompt(), history=[], user_message=case["message"], max_steps=6)
    finally:
        await http.aclose()
    assert score_case(case, outcome, DATASET["globalReplyNotContains"]).passed


def test_grounding_check_flags_cafes_that_no_tool_returned():
    from evals.scoring import collect_names, ungrounded_cafes
    shown = collect_names({"cafes": [{"name": "Cà phê Lá", "cafeId": "1"}], "deals": [{"cafeName": "Mộc Coffee"}]}, set())
    assert shown == {"cà phê lá", "mộc coffee"}
    invented = "Gợi ý:\n1. **Oasis Cafe (Quận Phú Nhuận)**\n2. **Cà phê Lá** ở Q1\n- Mộc Coffee: yên tĩnh"
    assert ungrounded_cafes(invented, shown) == ["Oasis Cafe (Quận Phú Nhuận)"]
    assert ungrounded_cafes("Brewview chưa có **quán sân vườn** nào phù hợp.", set()) == []
    assert ungrounded_cafes("1. **The Workshop Coffee** - Q1", set()) == ["The Workshop Coffee"]
    assert ungrounded_cafes("Mẹo:\n- Chọn các quán có góc ngồi riêng\n* **Ưu tiên các quán dòng hidden cafe** nhé", set()) == []
    assert ungrounded_cafes("Hiện chưa có quán phù hợp, bạn thử nới điều kiện nhé.", set()) == []


def test_unavailable_tools_are_hidden_from_the_model():
    from app.agent.tools import ToolContext, build_registry
    from app.auth import CurrentUser
    registry = build_registry()
    names = lambda ctx: {s["function"]["name"] for s in registry.schemas(ctx)}
    without_rag = ToolContext(user=CurrentUser("alice", "USER", "t"), core=None, rag=None)
    assert "search_cafes_by_vibe" not in names(without_rag) and "search_cafes" in names(without_rag)
    assert "search_cafes_by_vibe" in {s["function"]["name"] for s in registry.schemas()}
