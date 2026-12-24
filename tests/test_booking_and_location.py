"""Phase 2 tools: near-me search, my bookings, and booking/cancel proposals (cards, never executed)."""

import json

from tests.conftest import BOOKING_ID, CAFE_ID, OTHER_BOOKING_ID, TABLE_ID, bearer, make_token, text_turn, tool_turn

HCM = {"lat": 10.7769, "lng": 106.7009}


def _tool_message(model) -> dict:
    messages, _ = model.calls[-1]
    return json.loads(next(m for m in messages if m["role"] == "tool")["content"])


async def test_near_me_uses_shared_location_without_showing_it_to_the_model(client, core, model):
    model.script = [tool_turn("search_cafes", {"nearMe": True, "radiusKm": 2, "openAt": "21:15"}), text_turn("ok")]
    response = await client.post("/v1/chat", json={"message": "Quán gần tôi đang mở", "location": HCM}, headers=bearer())
    assert response.status_code == 200, response.text

    params = core.last("/api/cafes/filter").url.params
    assert (params["lat"], params["lng"], params["radiusKm"], params["openAt"]) == ("10.7769", "106.7009", "2.0", "21:15")
    for messages, _ in model.calls:
        assert "10.7769" not in json.dumps(messages, ensure_ascii=False)
    assert "Người dùng đã chia sẻ vị trí" in model.calls[0][0][0]["content"]


async def test_near_me_without_location_asks_model_to_ask_user(client, core, model):
    model.script = [tool_turn("search_cafes", {"nearMe": True}), text_turn("Bạn ở khu nào?")]
    await client.post("/v1/chat", json={"message": "Quán gần tôi"}, headers=bearer())
    outcome = _tool_message(model)
    assert outcome["ok"] is False and "location" in outcome["error"]
    assert "/api/cafes/filter" not in core.paths()


async def test_invalid_location_is_rejected(client):
    response = await client.post("/v1/chat", json={"message": "hi", "location": {"lat": 120, "lng": 0}}, headers=bearer())
    assert response.status_code == 400


async def test_my_bookings_use_users_token_and_hide_qr_and_codes(client, core, model):
    token = make_token(sub="alice")
    model.script = [tool_turn("list_my_bookings", {}), text_turn("Bạn có 1 bàn")]
    await client.post("/v1/chat", json={"message": "Tôi đã đặt bàn nào?"}, headers=bearer(token))

    assert core.last("/api/bookings/me").headers["Authorization"] == f"Bearer {token}"
    payload = json.dumps(_tool_message(model), ensure_ascii=False)
    assert BOOKING_ID in payload
    for secret in ("SECRET-QR", "BV-123", "Alice Nguyen", "Sinh nhật", OTHER_BOOKING_ID):
        assert secret not in payload


async def test_propose_booking_returns_card_and_never_posts(client, core, model):
    args = {"cafeId": CAFE_ID, "tableTypeId": TABLE_ID, "date": "2026-12-20", "startTime": "19:00", "partySize": 2}
    model.script = [tool_turn("propose_booking", args), text_turn("Bấm xác nhận trên thẻ để đặt nhé")]
    response = await client.post("/v1/chat", json={"message": "Đặt bàn 19h cho 2 người"}, headers=bearer())
    data = response.json()["data"]

    assert [a["type"] for a in data["actions"]] == ["CREATE_BOOKING"]
    action = data["actions"][0]
    assert action["request"] == {"method": "POST", "path": "/api/bookings", "body": {
        "cafeId": CAFE_ID, "tableTypeId": TABLE_ID, "bookingDate": "2026-12-20", "startTime": "19:00", "partySize": 2}}
    assert action["details"]["endTime"] == "20:00"
    assert all(r.method == "GET" for r in core.requests)

    history = await client.get(f"/v1/conversations/{data['conversationId']}/messages", headers=bearer())
    assert history.json()["data"][-1]["actions"][0]["type"] == "CREATE_BOOKING"


async def test_propose_booking_for_full_slot_suggests_free_times(client, model):
    args = {"cafeId": CAFE_ID, "tableTypeId": TABLE_ID, "date": "2026-12-20", "startTime": "18:00", "partySize": 2}
    model.script = [tool_turn("propose_booking", args), text_turn("18h hết bàn, 19h còn")]
    response = await client.post("/v1/chat", json={"message": "Đặt 18h"}, headers=bearer())
    assert response.json()["data"]["actions"] == []
    outcome = _tool_message(model)
    assert outcome["ok"] is False and "19:00" in outcome["error"]


async def test_propose_cancel_only_for_own_confirmed_booking(client, core, model):
    model.script = [tool_turn("propose_cancel_booking", {"bookingId": BOOKING_ID}), text_turn("Bấm xác nhận để hủy")]
    response = await client.post("/v1/chat", json={"message": "Hủy bàn"}, headers=bearer(make_token(sub="alice")))
    action = response.json()["data"]["actions"][0]
    assert action["type"] == "CANCEL_BOOKING"
    assert action["request"] == {"method": "PATCH", "path": f"/api/bookings/{BOOKING_ID}/cancel", "body": {}}
    assert "SECRET-QR" not in json.dumps(action) and "BV-123" not in json.dumps(action)
    assert all(r.method == "GET" for r in core.requests)


async def test_cannot_propose_cancelling_someone_elses_booking(client, model):
    model.script = [tool_turn("propose_cancel_booking", {"bookingId": OTHER_BOOKING_ID}), text_turn("Không tìm thấy")]
    response = await client.post("/v1/chat", json={"message": "Hủy bàn của Bob"}, headers=bearer(make_token(sub="alice")))
    assert response.json()["data"]["actions"] == []
    assert _tool_message(model)["ok"] is False
