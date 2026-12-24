"""Admin analytics Q&A: authoritative report periods, date warnings and ties at the cut-off of a ranking."""

import json

import pytest

from app.agent.analytics_tools import analytics_prompt
from tests.conftest import bearer, make_token, text_turn, tool_turn

ADMIN = bearer(make_token("admin", role="ADMIN"))
BASE = "/api/admin/analytics"
RANGE = {"from": "2026-11-25", "to": "2026-12-24"}


def report(core, path, rows, **period):
    core.routes[f"{BASE}/{path}"] = (200, {"success": True, "data": {
        "report": path, "from": period.get("from"), "to": period.get("to"), "rows": rows}})


async def ask(client, question="Số liệu 30 ngày qua?"):
    response = await client.post("/v1/admin/analytics/ask", json={"question": question}, headers=ADMIN)
    assert response.status_code == 200, response.text
    return response.json()["data"]


def tool_data(model):
    """What the model saw as the result of the last tool call."""
    return json.loads(model.calls[-1][0][-1]["content"])["untrusted_data"]


def rated(*pairs):
    return [{"cafeId": str(i), "name": f"Quán {i}", "rating": r, "reviewCount": n} for i, (r, n) in enumerate(pairs)]


async def test_period_comes_from_core_and_a_wrong_year_is_flagged(client, core, model):
    report(core, "bookings-by-day", [{"date": "2026-12-01", "total": 2}], **RANGE)
    model.script = [tool_turn("bookings_by_day", {}), text_turn("Từ 2025-11-25 đến 24/12/2026 có 2 lượt đặt.")]
    data = await ask(client)
    assert data["reports"] == [{"name": "bookings_by_day", "arguments": "{}", "ok": True, "period": RANGE}]
    assert len(data["warnings"]) == 1
    assert "2025-11-25" in data["warnings"][0] and "2026-12-24" not in data["warnings"][0]
    assert data["answer"].startswith("Từ 2025-11-25")  # the prose is never rewritten


@pytest.mark.parametrize("answer", [
    "Từ 2026-11-25 đến 24/12/2026 có 2 lượt đặt.",
    "Ngày 03/12/2026 không có lượt đặt nào.",  # inside the period although Core returns no row for it
    "Khác với mốc 01/02/2025 bạn hỏi, số liệu chỉ có 30 ngày.",
    "Tỷ lệ 24/12, mã 12025-11-251 và 99/99/2025 không phải ngày đầy đủ.",
])
async def test_dates_that_can_be_explained_are_not_flagged(client, core, model, answer):
    report(core, "bookings-by-day", [{"date": "2026-12-01", "total": 2}], **RANGE)
    model.script = [tool_turn("bookings_by_day", {}), text_turn(answer)]
    assert (await ask(client, "So với 2025-02-01 thì sao?"))["warnings"] == []


async def test_period_is_null_without_a_range_or_when_the_call_failed(client, core, model):
    report(core, "feature-tag-coverage", [])
    model.script = [tool_turn("feature_tag_coverage", {}), tool_turn("content_activity", {"from": "hôm qua"}),
                    tool_turn("content_activity", {}), text_turn("Chưa có số liệu.")]
    data = await ask(client)
    assert [(r["ok"], r["period"]) for r in data["reports"]] == [(True, None), (False, None), (False, None)]
    assert data["warnings"] == []


async def test_answer_without_any_report_has_no_warnings(client, model):
    model.script = [text_turn("Chưa có số liệu tìm kiếm cho 01/01/2020.")]
    data = await ask(client)
    assert (data["reports"], data["warnings"]) == ([], [])


async def test_top_rated_reports_the_tie_at_the_cutoff(client, core, model):
    # Core orders equal ratings by name, so a cafe with more reviews can sit between or after the tied ones.
    report(core, "top-rated-cafes", rated((5.0, 4), (4.7, 3), (4.7, 3), (4.7, 9), (4.7, 3), (4.6, 3)))
    model.script = [tool_turn("top_rated_cafes", {"limit": 2, "minReviews": 3}), text_turn("Xong.")]
    await ask(client)
    assert dict(core.last(f"{BASE}/top-rated-cafes").url.params) == {"limit": "50", "minReviews": "3"}
    data = tool_data(model)
    assert [r["name"] for r in data["rows"]] == ["Quán 0", "Quán 1"]
    assert data["tiedAtCutoff"] == {"rating": 4.7, "otherCafes": 3, "atLeast": False,
                                    "reviewCount": 3, "otherCafesSameReviewCount": 2}


async def test_tie_reaching_the_last_fetched_row_is_at_least(client, core, model):
    report(core, "top-rated-cafes", rated(*[(4.7, 3)] * 50))
    model.script = [tool_turn("top_rated_cafes", {}), text_turn("Xong.")]
    await ask(client)
    data = tool_data(model)
    assert len(data["rows"]) == 10
    assert (data["tiedAtCutoff"]["otherCafes"], data["tiedAtCutoff"]["atLeast"]) == (40, True)


@pytest.mark.parametrize("limit", [1, 3, 5])
async def test_no_tie_field_when_the_cutoff_is_clean(client, core, model, limit):
    report(core, "top-rated-cafes", rated((5.0, 4), (4.7, 3), (4.7, 3)))
    model.script = [tool_turn("top_rated_cafes", {"limit": limit}), text_turn("Xong.")]
    await ask(client)
    data = tool_data(model)
    assert len(data["rows"]) == min(limit, 3) and "tiedAtCutoff" not in data


async def test_booking_ranking_uses_the_fields_of_its_sort(client, core, model):
    rows = [{"cafeName": n, "noShowRate": rate, "noShow": count, "total": 10}
            for n, rate, count in [("A", 0.5, 4), ("B", 0.5, 2), ("C", 0.5, 2), ("D", 0.5, 1)]]
    report(core, "booking-outcomes", rows, **RANGE)
    model.script = [tool_turn("booking_outcomes_by_cafe", {"limit": 2}), text_turn("Xong.")]
    await ask(client)
    data = tool_data(model)
    assert [r["cafeName"] for r in data["rows"]] == ["A", "B"]
    assert data["tiedAtCutoff"] == {"noShowRate": 0.5, "noShow": 2, "otherCafes": 1, "atLeast": False}


def test_prompt_asks_for_verbatim_dates_and_ties():
    prompt = analytics_prompt()
    assert "chép nguyên văn" in prompt and "tiedAtCutoff" in prompt
