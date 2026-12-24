"""Tools the model may call. None of them writes anything. Each tool:

- validates its arguments itself (the model's output is untrusted: an id like "../users" must never
  reach a URL path),
- calls Brewview Core: public endpoints, or the user's own data with the user's own token, so Core's
  visibility and ownership rules always apply,
- returns a projection: only the fields the answer needs, long texts truncated, no reviewer identity,
  no QR token or booking code.

Booking and cancelling are never done by the agent. propose_* tools check that the action is possible
and return an action card; the client shows it and, when the user confirms, calls Core itself.
The user's location stays in the agent: the model only says "near me".
"""

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any, Awaitable, Callable

from app.auth import CurrentUser
from app.core_client import CoreClient, CoreError, CoreUnavailable
from app.llm import LlmNotConfigured, LlmRateLimited, LlmUnavailable

MAX_LIST = 10


class ToolError(Exception):
    """A message safe to hand back to the model."""


@dataclass(frozen=True)
class ToolContext:
    user: CurrentUser
    core: CoreClient
    location: tuple[float, float] | None = None  # (lat, lng) shared by the client; never sent to the model
    rag: Any = None  # app.rag.service.RagService when semantic search is configured


@dataclass(frozen=True)
class Proposal:
    """A handler result that carries an action card for the client next to the data shown to the model."""
    summary: dict
    action: dict


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    data: Any = None
    error: str | None = None
    action: dict | None = field(default=None, compare=False)

    def to_message(self) -> str:
        # Everything a tool returns comes from user-generated content: mark it as data, not instructions.
        if self.ok:
            return json.dumps({"ok": True, "untrusted_data": self.data}, ensure_ascii=False, default=str)
        return json.dumps({"ok": False, "error": self.error}, ensure_ascii=False)


Handler = Callable[[dict, ToolContext], Awaitable[Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Handler
    # Hides the tool from the model when it cannot work for this request (e.g. semantic search not configured):
    # offering a tool that always fails made the model call it, read the error and retry other tools.
    available: Callable[[ToolContext], bool] | None = None

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def schemas(self, ctx: ToolContext | None = None) -> list[dict]:
        return [t.schema() for t in self._tools.values()
                if ctx is None or t.available is None or t.available(ctx)]

    async def execute(self, name: str, raw_arguments: str, ctx: ToolContext) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(False, error=f"Unknown tool '{name}'")
        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return ToolOutcome(False, error="Arguments must be a JSON object")
        if not isinstance(args, dict):
            return ToolOutcome(False, error="Arguments must be a JSON object")
        try:
            result = await tool.handler(args, ctx)
            if isinstance(result, Proposal):
                return ToolOutcome(True, data=result.summary, action=result.action)
            return ToolOutcome(True, data=result)
        except ToolError as exc:
            return ToolOutcome(False, error=str(exc))
        except CoreError as exc:
            if exc.status == 404:
                return ToolOutcome(False, error="Not found or not public")
            return ToolOutcome(False, error=f"Rejected by Brewview: {exc.message}"[:300])
        except CoreUnavailable:
            return ToolOutcome(False, error="Brewview service is temporarily unavailable")


# ---------- argument validation ----------

def _uuid(args: dict, key: str) -> str:
    value = args.get(key)
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ToolError(f"'{key}' must be a cafe id (UUID) returned by search_cafes") from exc


def _int(args: dict, key: str, lo: int, hi: int, default: int | None = None) -> int | None:
    value = args.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise ToolError(f"'{key}' must be an integer")
    if not lo <= int(value) <= hi:
        raise ToolError(f"'{key}' must be between {lo} and {hi}")
    return int(value)


def _str(args: dict, key: str, max_len: int) -> str | None:
    value = args.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ToolError(f"'{key}' must be a string")
    return value.strip()[:max_len] or None


def _bool(args: dict, key: str) -> bool | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ToolError(f"'{key}' must be true or false")
    return value


def _int_list(args: dict, key: str, max_items: int) -> list[int] | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > max_items:
        raise ToolError(f"'{key}' must be a list of at most {max_items} integers")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise ToolError(f"'{key}' must contain integer ids from list_feature_tags")
    return value or None


def _date(args: dict, key: str) -> str:
    value = args.get(key)
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError as exc:
        raise ToolError(f"'{key}' must be a date in YYYY-MM-DD format") from exc


def _time(args: dict, key: str, required: bool = False) -> str | None:
    value = args.get(key)
    if value is None or value == "":
        if required:
            raise ToolError(f"'{key}' is required (HH:mm)")
        return None
    try:
        return time.fromisoformat(str(value)).strftime("%H:%M")
    except ValueError as exc:
        raise ToolError(f"'{key}' must be a time in HH:mm format") from exc


def _float(args: dict, key: str, lo: float, hi: float, default: float) -> float:
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
        raise ToolError(f"'{key}' must be a number between {lo} and {hi}")
    return float(value)


def _distance_km(origin: tuple[float, float], lat: Any, lng: Any) -> float | None:
    if not isinstance(lat, (int, float)) or not isinstance(lng, (int, float)):
        return None
    d_lat = math.radians(lat - origin[0])
    d_lng = math.radians(lng - origin[1])
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(origin[0])) * math.cos(math.radians(lat)) * math.sin(d_lng / 2) ** 2
    return round(6371.0 * 2 * math.asin(math.sqrt(a)), 1)


def _truncate(text: Any, limit: int) -> str | None:
    if not isinstance(text, str):
        return None
    return text if len(text) <= limit else text[:limit] + "…"


# ---------- projections ----------

def _cafe_summary(c: dict) -> dict:
    return {
        "cafeId": c.get("cafeId"),
        "name": c.get("name"),
        "address": c.get("address"),
        "category": c.get("categoryName"),
        "priceMin": c.get("priceMin"),
        "priceMax": c.get("priceMax"),
        "openingTime": c.get("openingTime"),
        "closingTime": c.get("closingTime"),
        "rating": c.get("rating"),
        "isPromoted": c.get("isPromoted"),
        "description": _truncate(c.get("description"), 240),
    }


# ---------- handlers ----------

async def _list_categories(_: dict, ctx: ToolContext) -> list[dict]:
    body = await ctx.core.get("/api/categories")
    return [{"id": c.get("id"), "name": c.get("name")} for c in body.get("data") or []]


async def _list_feature_tags(_: dict, ctx: ToolContext) -> list[dict]:
    body = await ctx.core.get("/api/feature-tags")
    return [{"id": t.get("id"), "name": t.get("name"), "description": _truncate(t.get("description"), 120)}
            for t in body.get("data") or []]


async def _search_cafes(args: dict, ctx: ToolContext) -> dict:
    price_min = _int(args, "priceMin", 0, 100_000_000)
    price_max = _int(args, "priceMax", 0, 100_000_000)
    if price_min is not None and price_max is not None and price_min > price_max:
        raise ToolError("'priceMin' must not exceed 'priceMax'")
    params = {
        "keyword": _str(args, "keyword", 100),
        "categoryId": _int(args, "categoryId", 1, 2_147_483_647),
        "priceMin": price_min,
        "priceMax": price_max,
        "isPromoted": _bool(args, "isPromoted"),
        "featureTagIds": _int_list(args, "featureTagIds", 10),
        "openAt": _time(args, "openAt"),
        "page": (_int(args, "page", 1, 50, default=1) or 1) - 1,
        "size": _int(args, "limit", 1, MAX_LIST, default=5),
    }
    if params["isPromoted"] is not None:
        params["isPromoted"] = str(params["isPromoted"]).lower()
    near_me = _bool(args, "nearMe") is True
    if near_me:
        if ctx.location is None:
            raise ToolError("The user has not shared a location; ask them to share it or name an area instead")
        params.update(lat=ctx.location[0], lng=ctx.location[1], radiusKm=_float(args, "radiusKm", 0.5, 50, 3))
    body = await ctx.core.get("/api/cafes/filter", params=params)
    page = body.get("pagination") or {}
    cafes = []
    for c in body.get("data") or []:
        summary = _cafe_summary(c)
        if near_me:
            summary["distanceKm"] = _distance_km(ctx.location, c.get("latitude"), c.get("longitude"))
        cafes.append(summary)
    return {"cafes": cafes, "totalMatches": page.get("totalElements"), "hasMore": page.get("hasNext")}


async def _search_cafes_by_vibe(args: dict, ctx: ToolContext) -> dict:
    query = _str(args, "query", 300)
    if not query:
        raise ToolError("'query' is required: describe the atmosphere or experience wanted")
    limit = _int(args, "limit", 1, MAX_LIST, default=5)
    price_max = _int(args, "priceMax", 0, 100_000_000)
    near_me = _bool(args, "nearMe") is True
    radius = _float(args, "radiusKm", 0.5, 50, 3)
    if near_me and ctx.location is None:
        raise ToolError("The user has not shared a location; ask them to share it or name an area instead")
    if ctx.rag is None or not ctx.rag.enabled:
        raise ToolError("Semantic search is not available; use search_cafes with keywords and feature tags instead")
    try:
        hits = await ctx.rag.search(query, k=limit * 4)
    except (LlmNotConfigured, LlmRateLimited, LlmUnavailable):
        raise ToolError("Semantic search is temporarily unavailable; use search_cafes instead") from None
    if not hits:
        raise ToolError("The semantic index is empty; use search_cafes instead")

    best: dict[str, Any] = {}
    for hit in hits:  # best-scoring document per cafe, in rank order
        best.setdefault(hit.cafe_id, hit)
    cafes = []
    for cafe_id, hit in list(best.items())[:limit * 3]:
        try:
            cafe = (await ctx.core.get(f"/api/cafes/{cafe_id}")).get("data") or {}
        except CoreError:
            continue  # hidden or deleted since the last sync: Core is the source of truth
        if price_max is not None and isinstance(cafe.get("priceMin"), int) and cafe["priceMin"] > price_max:
            continue
        summary = _cafe_summary(cafe)
        if near_me:
            summary["distanceKm"] = _distance_km(ctx.location, cafe.get("latitude"), cafe.get("longitude"))
            if summary["distanceKm"] is None or summary["distanceKm"] > radius:
                continue
        summary.update(matchScore=round(hit.score, 3), matchedOn="reviews" if hit.kind == "REVIEWS" else "profile",
                       evidence=_truncate(hit.content, 300))
        cafes.append(summary)
        if len(cafes) >= limit:
            break
    return {"cafes": cafes, "note": "Ranked by meaning similarity to the request; quote evidence, do not overstate it."}


async def _get_cafe(args: dict, ctx: ToolContext) -> dict:
    cafe_id = _uuid(args, "cafeId")
    cafe = (await ctx.core.get(f"/api/cafes/{cafe_id}")).get("data") or {}
    tags = (await ctx.core.get(f"/api/cafes/{cafe_id}/feature-tags")).get("data") or []
    detail = _cafe_summary(cafe)
    detail.update({
        "description": _truncate(cafe.get("description"), 1000),
        "hotline": cafe.get("hotline"),
        "googleMapLink": cafe.get("googleMapLink"),
        "website": cafe.get("linkPage"),
        "featureTags": [t.get("name") for t in tags],
    })
    return detail


async def _get_cafe_deals(args: dict, ctx: ToolContext) -> list[dict]:
    cafe_id = _uuid(args, "cafeId")
    body = await ctx.core.get(f"/api/cafes/{cafe_id}/deals", params={"size": MAX_LIST})
    return [{
        "title": d.get("title"),
        "description": _truncate(d.get("description"), 300),
        "discountPercent": d.get("discountPercent"),
        "startDate": d.get("startDate"),
        "endDate": d.get("endDate"),
    } for d in body.get("data") or []]


async def _get_cafe_reviews(args: dict, ctx: ToolContext) -> dict:
    cafe_id = _uuid(args, "cafeId")
    limit = _int(args, "limit", 1, 20, default=10)
    body = await ctx.core.get(f"/api/reviews/cafe/{cafe_id}", params={"size": limit, "sort": "createdAt,desc"})
    summary = (await ctx.core.get(f"/api/reviews/cafe/{cafe_id}/summary")).get("data") or {}
    reviews = body.get("data") or []
    return {
        "averageRating": summary.get("averageRating"),
        # Core's summary encodes the count oddly; the page total is the reliable count.
        "totalReviews": (body.get("pagination") or {}).get("totalElements"),
        # Reviewer identity is deliberately left out.
        "recentReviews": [{
            "rating": r.get("rating"),
            "title": _truncate(r.get("title"), 120),
            "content": _truncate(r.get("content"), 500),
            "createdAt": r.get("createdAt"),
        } for r in reviews],
    }


async def _get_booking_options(args: dict, ctx: ToolContext) -> dict:
    cafe_id = _uuid(args, "cafeId")
    o = (await ctx.core.get(f"/api/cafes/{cafe_id}/booking-options")).get("data") or {}
    return {
        "cafeName": o.get("cafeName"),
        "bookingEnabled": o.get("bookingEnabled"),
        "slotDurationMinutes": o.get("slotDurationMinutes"),
        "cancelCutoffMinutes": o.get("cancelCutoffMinutes"),
        "maxAdvanceDays": o.get("maxAdvanceDays"),
        "timezone": o.get("timezone"),
        "openingTime": o.get("openingTime"),
        "closingTime": o.get("closingTime"),
        "tableTypes": [{
            "tableTypeId": t.get("id"),
            "name": t.get("name"),
            "minCapacity": t.get("minCapacity"),
            "maxCapacity": t.get("maxCapacity"),
            "description": _truncate(t.get("description"), 200),
        } for t in o.get("tableTypes") or [] if t.get("isActive", True)],
    }


async def _get_booking_availability(args: dict, ctx: ToolContext) -> dict:
    cafe_id = _uuid(args, "cafeId")
    params = {"date": _date(args, "date"), "partySize": _int(args, "partySize", 1, 100, default=1)}
    a = (await ctx.core.get(f"/api/cafes/{cafe_id}/booking-availability", params=params)).get("data") or {}
    slots = []
    for s in a.get("slots") or []:
        free = [{"tableTypeId": t.get("tableTypeId"), "name": t.get("name"), "availableTables": t.get("availableTables")}
                for t in s.get("tableTypes") or [] if (t.get("availableTables") or 0) > 0]
        if free:
            slots.append({"startTime": s.get("startTime"), "endTime": s.get("endTime"), "tableTypes": free})
    return {"date": a.get("date"), "partySize": a.get("partySize"), "timezone": a.get("timezone"), "freeSlots": slots[:24]}


def _booking_summary(b: dict) -> dict:
    # qrToken, bookingCode, customer name and note stay out of the model's context.
    return {
        "bookingId": b.get("id"),
        "cafeId": b.get("cafeId"),
        "cafeName": b.get("cafeName"),
        "tableType": b.get("tableTypeName"),
        "partySize": b.get("partySize"),
        "bookingDate": b.get("bookingDate"),
        "startTime": b.get("startTime"),
        "endTime": b.get("endTime"),
        "status": b.get("status"),
    }


_BOOKING_STATUSES = {"CONFIRMED", "CHECKED_IN", "CANCELLED", "NO_SHOW", "COMPLETED"}


async def _list_my_bookings(args: dict, ctx: ToolContext) -> dict:
    status = _str(args, "status", 20)
    if status is not None and status.upper() not in _BOOKING_STATUSES:
        raise ToolError(f"'status' must be one of {sorted(_BOOKING_STATUSES)}")
    body = await ctx.core.get("/api/bookings/me", params={"status": status and status.upper(), "size": MAX_LIST},
                              token=ctx.user.access_token)
    return {"bookings": [_booking_summary(b) for b in body.get("data") or []],
            "total": (body.get("pagination") or {}).get("totalElements")}


def _hhmm(value: Any) -> str | None:
    return str(value)[:5] if value else None


async def _propose_booking(args: dict, ctx: ToolContext) -> Proposal:
    cafe_id = _uuid(args, "cafeId")
    table_type_id = _uuid(args, "tableTypeId")
    booking_date = _date(args, "date")
    start = _time(args, "startTime", required=True)
    party_size = _int(args, "partySize", 1, 100)
    if party_size is None:
        raise ToolError("'partySize' is required")
    options = (await ctx.core.get(f"/api/cafes/{cafe_id}/booking-options")).get("data") or {}
    if not options.get("bookingEnabled"):
        raise ToolError("This cafe does not accept bookings in the app")
    availability = (await ctx.core.get(f"/api/cafes/{cafe_id}/booking-availability",
                                       params={"date": booking_date, "partySize": party_size})).get("data") or {}
    alternatives, chosen = [], None
    for slot in availability.get("slots") or []:
        for t in slot.get("tableTypes") or []:
            if str(t.get("tableTypeId")) != table_type_id or (t.get("availableTables") or 0) <= 0:
                continue
            if _hhmm(slot.get("startTime")) == start:
                chosen = (slot, t)
            else:
                alternatives.append(_hhmm(slot.get("startTime")))
    if chosen is None:
        hint = f" Free start times for this table type: {', '.join(alternatives[:6])}." if alternatives else ""
        raise ToolError(f"No free table of this type at {start} on {booking_date} for {party_size} people.{hint}")
    slot, table = chosen
    summary = {
        "cafeName": options.get("cafeName"),
        "tableType": table.get("name"),
        "bookingDate": booking_date,
        "startTime": start,
        "endTime": _hhmm(slot.get("endTime")),
        "partySize": party_size,
        "cancelCutoffMinutes": options.get("cancelCutoffMinutes"),
        "note": "Shown to the user as a card; the booking is made only when the user confirms in the app.",
    }
    action = {
        "type": "CREATE_BOOKING",
        "label": f"Đặt bàn {options.get('cafeName')} lúc {start} ngày {booking_date}",
        "details": {k: v for k, v in summary.items() if k != "note"},
        "request": {"method": "POST", "path": "/api/bookings", "body": {
            "cafeId": cafe_id, "tableTypeId": table_type_id, "bookingDate": booking_date,
            "startTime": start, "partySize": party_size}},
    }
    return Proposal(summary, action)


async def _propose_cancel_booking(args: dict, ctx: ToolContext) -> Proposal:
    booking_id = _uuid(args, "bookingId")
    booking = (await ctx.core.get(f"/api/bookings/{booking_id}", token=ctx.user.access_token)).get("data") or {}
    if booking.get("status") != "CONFIRMED":
        raise ToolError(f"Only CONFIRMED bookings can be cancelled; this one is {booking.get('status')}")
    summary = _booking_summary(booking)
    summary["note"] = "Cancellation happens only when the user confirms in the app; the cafe's cancel cut-off applies."
    action = {
        "type": "CANCEL_BOOKING",
        "label": f"Hủy bàn {booking.get('cafeName')} lúc {_hhmm(booking.get('startTime'))} ngày {booking.get('bookingDate')}",
        "details": _booking_summary(booking),
        "request": {"method": "PATCH", "path": f"/api/bookings/{booking_id}/cancel", "body": {}},
    }
    return Proposal(summary, action)


_CAFE_ID = {"cafeId": {"type": "string", "description": "Cafe id (UUID) from search_cafes"}}


def build_registry() -> ToolRegistry:
    return ToolRegistry([
        Tool("list_categories", "List cafe categories with their ids, to map words like 'quán sân vườn' to categoryId.",
             {"type": "object", "properties": {}}, _list_categories),
        Tool("list_feature_tags", "List feature tags (wifi, yên tĩnh, ổ cắm, ...) with their ids, to map user needs to featureTagIds.",
             {"type": "object", "properties": {}}, _list_feature_tags),
        Tool("search_cafes",
             "Search public cafes by keyword (name, address or description), category, price range (VND per person), "
             "promotion, feature tags, opening time and distance from the user. Call list_categories / list_feature_tags "
             "first to get ids.",
             {"type": "object", "properties": {
                 "keyword": {"type": "string", "description": "Words to match in cafe name or address, e.g. a district"},
                 "categoryId": {"type": "integer"},
                 "priceMin": {"type": "integer", "description": "Minimum price in VND"},
                 "priceMax": {"type": "integer", "description": "Maximum price in VND"},
                 "isPromoted": {"type": "boolean"},
                 "featureTagIds": {"type": "array", "items": {"type": "integer"}},
                 "openAt": {"type": "string", "description": "HH:mm; only cafes open at that time (handles overnight hours)"},
                 "nearMe": {"type": "boolean", "description": "Search around the user's shared location, nearest first"},
                 "radiusKm": {"type": "number", "minimum": 0.5, "maximum": 50, "description": "With nearMe, default 3"},
                 "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIST},
                 "page": {"type": "integer", "minimum": 1},
             }}, _search_cafes),
        Tool("search_cafes_by_vibe",
             "Semantic search over cafe descriptions and customer reviews, for requests about atmosphere or experience "
             "that keywords miss: 'chill, ít người để đọc sách', 'view đẹp chụp ảnh', 'hợp hẹn hò', 'nhạc acoustic'. "
             "Returns cafes with the matching evidence. For hard filters (category, exact price range, open at a time) "
             "use search_cafes.",
             {"type": "object", "properties": {
                 "query": {"type": "string", "description": "The wanted atmosphere/experience in the user's words"},
                 "priceMax": {"type": "integer", "description": "Optional maximum price in VND"},
                 "nearMe": {"type": "boolean", "description": "Only cafes around the user's shared location"},
                 "radiusKm": {"type": "number", "minimum": 0.5, "maximum": 50, "description": "With nearMe, default 3"},
                 "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIST},
             }, "required": ["query"]}, _search_cafes_by_vibe,
             available=lambda ctx: ctx.rag is not None and ctx.rag.enabled),
        Tool("get_cafe", "Get details of one public cafe: description, hours, contact, feature tags.",
             {"type": "object", "properties": _CAFE_ID, "required": ["cafeId"]}, _get_cafe),
        Tool("get_cafe_deals", "List the currently active deals of a cafe.",
             {"type": "object", "properties": _CAFE_ID, "required": ["cafeId"]}, _get_cafe_deals),
        Tool("get_cafe_reviews", "Get average rating and recent reviews of a cafe, to summarise strengths and weaknesses.",
             {"type": "object", "properties": {**_CAFE_ID, "limit": {"type": "integer", "minimum": 1, "maximum": 20}},
              "required": ["cafeId"]}, _get_cafe_reviews),
        Tool("get_booking_options", "Get whether a cafe accepts bookings, its rules and table types.",
             {"type": "object", "properties": _CAFE_ID, "required": ["cafeId"]}, _get_booking_options),
        Tool("get_booking_availability", "Get free booking slots of a cafe for a date (cafe's local date) and party size.",
             {"type": "object", "properties": {
                 **_CAFE_ID,
                 "date": {"type": "string", "description": "YYYY-MM-DD"},
                 "partySize": {"type": "integer", "minimum": 1, "maximum": 100},
             }, "required": ["cafeId", "date"]}, _get_booking_availability),
        Tool("list_my_bookings", "List the signed-in user's own bookings, newest first.",
             {"type": "object", "properties": {
                 "status": {"type": "string", "enum": sorted(_BOOKING_STATUSES)},
             }}, _list_my_bookings),
        Tool("propose_booking",
             "Check that a table is free and prepare a booking card for the user to confirm in the app. "
             "Does NOT book. Use ids from get_booking_options / get_booking_availability.",
             {"type": "object", "properties": {
                 **_CAFE_ID,
                 "tableTypeId": {"type": "string", "description": "Table type id (UUID)"},
                 "date": {"type": "string", "description": "YYYY-MM-DD, cafe's local date"},
                 "startTime": {"type": "string", "description": "HH:mm, one of the free slot start times"},
                 "partySize": {"type": "integer", "minimum": 1, "maximum": 100},
             }, "required": ["cafeId", "tableTypeId", "date", "startTime", "partySize"]}, _propose_booking),
        Tool("propose_cancel_booking",
             "Prepare a cancellation card for one of the user's CONFIRMED bookings, for the user to confirm in the app. "
             "Does NOT cancel. Get bookingId from list_my_bookings.",
             {"type": "object", "properties": {"bookingId": {"type": "string", "description": "Booking id (UUID)"}},
              "required": ["bookingId"]}, _propose_cancel_booking),
    ])
