import json

import httpx
import pytest

from app.agent.loop import FALLBACK_REPLY, MAX_TOOL_CALLS_PER_STEP, run_agent
from app.agent.tools import ToolContext, build_registry
from app.auth import CurrentUser
from app.core_client import CoreClient
from app.llm import ChatTurn, ToolCall
from tests.conftest import CAFE_ID, FakeCore, FakeModel, text_turn, tool_turn


@pytest.fixture
async def ctx():
    fake = FakeCore()
    core = CoreClient("http://core.test", 5, transport=httpx.MockTransport(fake.handler))
    yield ToolContext(user=CurrentUser("alice", "USER", "tok"), core=core), fake
    await core.aclose()


async def _run(model, ctx, max_steps=4):
    return await run_agent(model, build_registry(), ctx, "system", [], "câu hỏi", max_steps)


async def test_final_answer_without_tools(ctx):
    result = await _run(FakeModel([text_turn("Xin chào")]), ctx[0])
    assert result.reply == "Xin chào"
    assert result.model_calls == 1 and result.tool_traces == []


async def test_stops_after_max_steps_and_forces_answer(ctx):
    looping = FakeModel([tool_turn("list_categories", {}, f"c{i}") for i in range(3)] + [text_turn("Trả lời cuối")])
    result = await _run(looping, ctx[0], max_steps=3)
    assert result.stopped_reason == "max_steps"
    assert result.reply == "Trả lời cuối"
    assert looping.calls[-1][1] == []  # final call offers no tools


async def test_every_tool_call_gets_a_tool_message(ctx):
    calls = [ToolCall(f"c{i}", "list_categories", "{}") for i in range(MAX_TOOL_CALLS_PER_STEP + 2)]
    model = FakeModel([ChatTurn(content=None, tool_calls=calls), text_turn("ok")])
    result = await _run(model, ctx[0])
    tool_messages = [m for m in model.calls[-1][0] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == [c.id for c in calls]
    assert [t.ok for t in result.tool_traces][-2:] == [False, False]


async def test_unknown_tool_and_bad_json_return_errors_to_model(ctx):
    model = FakeModel([
        ChatTurn(content=None, tool_calls=[ToolCall("a", "drop_tables", "{}"), ToolCall("b", "get_cafe", "{not json")]),
        text_turn("ok"),
    ])
    result = await _run(model, ctx[0])
    assert [t.ok for t in result.tool_traces] == [False, False]
    assert "Unknown tool" in result.tool_traces[0].error


async def test_path_injection_in_cafe_id_never_reaches_core(ctx):
    context, fake = ctx
    model = FakeModel([tool_turn("get_cafe", {"cafeId": "../users"}), text_turn("ok")])
    result = await _run(model, context)
    assert result.tool_traces[0].ok is False
    assert fake.requests == []


async def test_search_projection_hides_owner_id(ctx):
    context, _ = ctx
    model = FakeModel([tool_turn("search_cafes", {"keyword": "Q1"}), text_turn("ok")])
    await _run(model, context)
    tool_message = next(m for m in model.calls[-1][0] if m["role"] == "tool")
    payload = json.loads(tool_message["content"])
    assert payload["untrusted_data"]["cafes"][0]["cafeId"] == CAFE_ID
    assert "secret-owner" not in tool_message["content"]


async def test_invalid_arguments_are_explained(ctx):
    model = FakeModel([tool_turn("search_cafes", {"priceMin": 90000, "priceMax": 10000}), text_turn("ok")])
    result = await _run(model, ctx[0])
    assert "priceMin" in result.tool_traces[0].error


async def test_empty_model_reply_falls_back(ctx):
    result = await _run(FakeModel([ChatTurn(content="  ")]), ctx[0])
    assert result.reply == FALLBACK_REPLY
