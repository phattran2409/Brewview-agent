from app.llm import ChatTurn, ToolCall
from tests.conftest import CAFE_ID, bearer, make_token, text_turn, tool_turn


async def test_chat_runs_tools_and_persists_conversation(client, core, model):
    model.script = [
        tool_turn("search_cafes", {"keyword": "Q1", "priceMax": 60000}),
        text_turn("Gợi ý: Cà phê Lá ở Q1."),
    ]
    response = await client.post("/v1/chat", json={"message": "Quán yên tĩnh ở Q1 dưới 60k?"}, headers=bearer())
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["reply"] == "Gợi ý: Cà phê Lá ở Q1."
    assert data["toolCalls"] == [{"name": "search_cafes", "ok": True}]
    assert "/api/cafes/filter" in core.paths()

    history = await client.get(f"/v1/conversations/{data['conversationId']}/messages", headers=bearer())
    assert [m["role"] for m in history.json()["data"]] == ["user", "assistant"]


async def test_follow_up_sends_previous_turns_to_model(client, model):
    model.script = [text_turn("Chào bạn"), text_turn("Có wifi")]
    first = await client.post("/v1/chat", json={"message": "Xin chào"}, headers=bearer())
    conversation_id = first.json()["data"]["conversationId"]
    await client.post("/v1/chat", json={"conversationId": conversation_id, "message": "Có wifi không?"}, headers=bearer())

    messages, _ = model.calls[-1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "Xin chào"


async def test_other_users_conversation_is_not_found(client, model):
    model.script = [text_turn("ok")]
    first = await client.post("/v1/chat", json={"message": "Xin chào"}, headers=bearer(make_token(sub="alice")))
    conversation_id = first.json()["data"]["conversationId"]

    bob = bearer(make_token(sub="bob"))
    response = await client.post("/v1/chat", json={"conversationId": conversation_id, "message": "đọc trộm"}, headers=bob)
    assert response.status_code == 404
    assert (await client.get(f"/v1/conversations/{conversation_id}/messages", headers=bob)).status_code == 404
    assert (await client.get("/v1/conversations", headers=bob)).json()["data"] == []


async def test_blank_or_too_long_message_is_rejected(client):
    assert (await client.post("/v1/chat", json={"message": "   "}, headers=bearer())).status_code == 400
    assert (await client.post("/v1/chat", json={"message": "x" * 2001}, headers=bearer())).status_code == 400


async def test_rate_limit_per_user(client, model):
    client.app.state.limiter._limit = 2
    model.script = [text_turn("1"), text_turn("2"), text_turn("3")]
    for _ in range(2):
        assert (await client.post("/v1/chat", json={"message": "hi"}, headers=bearer())).status_code == 200
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer())
    assert response.status_code == 429


async def test_review_text_reaches_model_as_untrusted_data_without_reviewer_identity(client, model):
    model.script = [tool_turn("get_cafe_reviews", {"cafeId": CAFE_ID}), text_turn("Tóm tắt")]
    await client.post("/v1/chat", json={"message": "Review quán này?"}, headers=bearer())

    messages, _ = model.calls[-1]
    tool_message = next(m for m in messages if m["role"] == "tool")
    assert '"untrusted_data"' in tool_message["content"]
    assert "Nguyễn Văn A" not in tool_message["content"]
    assert "u-123" not in tool_message["content"]
    assert '"totalReviews": 7' in tool_message["content"]
    assert "untrusted_data" in messages[0]["content"]  # system prompt explains the marker


async def test_llm_provider_quota_maps_to_429(client, model):
    from app.llm import LlmRateLimited

    async def failing(*_):
        raise LlmRateLimited("quota")
    model.complete = failing
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer())
    assert response.status_code == 429
    assert response.json()["errorCode"] == "LLM_RATE_LIMITED"


async def test_health(client):
    assert (await client.get("/health")).json()["status"] == "ok"


async def test_provider_fields_of_tool_calls_are_sent_back(client, model):
    # Gemini rejects the follow-up request unless each tool call keeps its thought_signature.
    signed = ChatTurn(content=None, prompt_tokens=10, completion_tokens=5, tool_calls=[ToolCall(
        "call_1", "list_categories", "{}", extra={"extra_content": {"google": {"thought_signature": "sig-abc"}}})])
    model.script = [signed, text_turn("Có các loại hình sau.")]
    response = await client.post("/v1/chat", json={"message": "Có những loại quán nào?"}, headers=bearer())
    assert response.status_code == 200, response.text
    echoed = model.calls[1][0][-2]
    assert echoed["role"] == "assistant"
    assert echoed["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig-abc"}}
    assert echoed["tool_calls"][0]["id"] == "call_1"
