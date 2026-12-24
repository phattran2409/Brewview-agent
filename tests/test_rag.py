import json

import httpx
import pytest

from app.agent.tools import ToolContext, build_registry
from app.auth import CurrentUser
from app.core_client import CoreClient
from types import SimpleNamespace

from app.rag.embeddings import fit, ordered
from app.rag.service import RagService
from tests.conftest import CAFE_ID, FakeEmbedder, bearer, make_token, text_turn, tool_turn

GARDEN = CAFE_ID
BOOKS = "66666666-6666-6666-6666-666666666666"
GONE = "77777777-7777-7777-7777-777777777777"
ADMIN = bearer(make_token(sub="admin", role="ADMIN"))


def cafe(cafe_id, name, description, lat=10.77, lng=106.70, price_min=30000):
    return {"cafeId": cafe_id, "name": name, "address": "Q1", "categoryName": "Cà phê", "description": description,
            "priceMin": price_min, "priceMax": 80000, "openingTime": "07:00:00", "closingTime": "22:00:00",
            "latitude": lat, "longitude": lng, "ownerId": "owner-secret", "ownerName": "Chủ Bí Mật", "hotline": "0909111222"}


def seed(core, cafes):
    core.routes["/api/cafes"] = (200, {"success": True, "data": cafes, "pagination": {"hasNext": False}})
    for c in cafes:
        core.routes[f"/api/cafes/{c['cafeId']}"] = (200, {"success": True, "data": c})
        core.routes[f"/api/cafes/{c['cafeId']}/feature-tags"] = (200, {"success": True, "data": [{"name": "Wifi mạnh"}]})
    core.routes[f"/api/reviews/cafe/{BOOKS}"] = (200, {"success": True, "data": [
        {"userName": "Người Review Bí Mật", "rating": 5, "title": "Đọc sách", "content": "yên tĩnh nhạc nhẹ ngồi đọc sách cả chiều"}]})
    core.routes[f"/api/reviews/cafe/{GARDEN}"] = (200, {"success": True, "data": []})


GARDEN_CAFE = cafe(GARDEN, "Vườn Xanh", "sân vườn rộng nhiều cây xanh, có chỗ cho trẻ em chơi")
BOOKS_CAFE = cafe(BOOKS, "Trang Sách", "quán nhỏ trên lầu", lat=10.90, lng=106.90, price_min=60000)


def test_fit_cuts_matryoshka_vectors_and_normalizes():
    vector = fit([3.0, 4.0] + [0.0] * 766 + [9.0] * 10)
    assert len(vector) == 768 and vector[:2] == [0.6, 0.8]
    with pytest.raises(Exception):
        fit([1.0] * 10)


async def test_sync_indexes_public_text_only_and_skips_unchanged(client, core, embedder):
    seed(core, [GARDEN_CAFE, BOOKS_CAFE])
    rag = client.app.state.rag
    stats = await rag.sync(client.app.state.core)
    assert (stats["cafes"], stats["documents"], stats["embedded"], stats["deleted"]) == (2, 3, 3, 0)
    indexed = " ".join(text for batch in embedder.calls for text in batch)
    for secret in ("owner-secret", "Chủ Bí Mật", "0909111222", "Người Review Bí Mật"):
        assert secret not in indexed
    assert "Wifi mạnh" in indexed and "đọc sách" in indexed
    assert all(r.method == "GET" and "Authorization" not in r.headers for r in core.requests)

    again = await rag.sync(client.app.state.core)
    assert (again["embedded"], again["unchanged"]) == (0, 3)

    seed(core, [BOOKS_CAFE])  # the garden cafe was hidden in Core
    after = await rag.sync(client.app.state.core)
    assert after["deleted"] == 1 and await rag.count() == 2


async def test_vibe_search_ranks_by_meaning_rechecks_core_and_filters(client, core):
    seed(core, [GARDEN_CAFE, BOOKS_CAFE])
    rag = client.app.state.rag
    await rag.sync(client.app.state.core)
    ctx = ToolContext(user=CurrentUser("alice", "USER", "t"), core=client.app.state.core, rag=rag)
    registry = build_registry()

    outcome = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "yên tĩnh đọc sách nhạc nhẹ"}), ctx)
    assert outcome.ok, outcome.error
    first = outcome.data["cafes"][0]
    assert first["name"] == "Trang Sách" and first["matchedOn"] == "reviews" and "đọc sách" in first["evidence"]
    assert "ownerId" not in first

    cheap = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "yên tĩnh đọc sách", "priceMax": 50000}), ctx)
    assert [c["name"] for c in cheap.data["cafes"]] == ["Vườn Xanh"]

    near = ToolContext(user=ctx.user, core=ctx.core, rag=rag, location=(10.77, 106.70))
    nearby = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "đọc sách", "nearMe": True, "radiusKm": 2}), near)
    assert [c["name"] for c in nearby.data["cafes"]] == ["Vườn Xanh"]

    core.routes[f"/api/cafes/{BOOKS}"] = (404, {"success": False, "message": "Cafe not found"})  # hidden after sync
    stale = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "yên tĩnh đọc sách"}), ctx)
    assert "Trang Sách" not in [c["name"] for c in stale.data["cafes"]]


async def test_vibe_search_degrades_to_keyword_search_hint(core):
    http = CoreClient("http://core.test", 5, transport=httpx.MockTransport(core.handler))
    registry = build_registry()
    try:
        ctx = ToolContext(user=CurrentUser("alice", "USER", "t"), core=http, rag=None)
        outcome = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "chill"}), ctx)
        assert not outcome.ok and "search_cafes" in outcome.error
        disabled = RagService(FakeEmbedder(enabled=False), None, "sqlite")
        outcome = await registry.execute("search_cafes_by_vibe", json.dumps({"query": "chill"}),
                                         ToolContext(user=ctx.user, core=http, rag=disabled))
        assert not outcome.ok
    finally:
        await http.aclose()


async def test_chat_uses_vibe_tool_and_admin_can_trigger_sync(client, core, model):
    seed(core, [GARDEN_CAFE, BOOKS_CAFE])
    assert (await client.post("/v1/admin/rag/sync", headers=bearer())).status_code == 403
    response = await client.post("/v1/admin/rag/sync", headers=ADMIN)
    assert response.status_code == 200, response.text
    assert response.json()["data"]["embedded"] == 3

    model.script = [tool_turn("search_cafes_by_vibe", {"query": "chỗ yên tĩnh đọc sách"}), text_turn("Thử Trang Sách nhé.")]
    chat = await client.post("/v1/chat", json={"message": "Quán nào chill để đọc sách?"}, headers=bearer())
    assert chat.json()["data"]["toolCalls"] == [{"name": "search_cafes_by_vibe", "ok": True}]
    tool_message = model.calls[1][0][-1]["content"]
    assert "untrusted_data" in tool_message and "Trang Sách" in tool_message


def test_embeddings_keep_input_order_when_the_provider_omits_index():
    gemini = [SimpleNamespace(index=None, embedding=[1]), SimpleNamespace(index=None, embedding=[2])]
    assert [d.embedding for d in ordered(gemini)] == [[1], [2]]
    openai_style = [SimpleNamespace(index=1, embedding=[2]), SimpleNamespace(index=0, embedding=[1])]
    assert [d.embedding for d in ordered(openai_style)] == [[1], [2]]
