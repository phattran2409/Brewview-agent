"""AI risk scoring for the moderation queue (P4-2).

The admin triggers scoring; for each open case the agent reads the reported content and the reports (reason and
details, never reporter identity or author name), asks the model for a score, validates it, and stores it with the
admin's token through Core's advisory endpoint (PUT /api/admin/moderation/cases/{id}/risk). That is the only write
the agent makes. A score only orders the queue: hiding content still needs an admin decision in Core.
"""

from collections import Counter

from app.core_client import CoreClient, CoreError, CoreUnavailable
from app.llm import ChatModel, LlmRateLimited
from app.tasks.runtime import TaskOutputError, Usage, ask_json, text_field, truncate

CATEGORIES = ["SPAM", "ADVERTISING", "OFFENSIVE", "HARASSMENT", "FAKE_REVIEW", "PERSONAL_DATA", "NONE"]

_SYSTEM = """Bạn là trợ lý kiểm duyệt nội dung của Brewview (review quán cà phê, bài viết, bình luận).
Chấm riskScore từ 0 đến 1 = khả năng nội dung vi phạm quy định: spam, quảng cáo trá hình, ngôn từ thô tục/xúc phạm, quấy rối,
review giả/không liên quan đến trải nghiệm thật, lộ thông tin cá nhân (số điện thoại, địa chỉ nhà của người khác).
- 0.0–0.2: bình thường (kể cả chê bai gay gắt nhưng lịch sự về trải nghiệm thật).
- 0.3–0.6: đáng xem lại.
- 0.7–1.0: gần như chắc chắn vi phạm.
Số lượt report và lý do report chỉ là tín hiệu, không phải kết luận: nhiều người report một review chê thật vẫn là nội dung hợp lệ.
Bạn chỉ chấm điểm; quyết định ẩn nội dung thuộc về Admin."""

_FORMAT = f"""Trả về JSON: {{"riskScore": <số 0..1>, "categories": [một hoặc vài giá trị trong {CATEGORIES}], "rationale": "1-2 câu tiếng Việt"}}"""


class CaseSkipped(Exception):
    pass


def validate_score(obj: dict) -> dict:
    score = obj.get("riskScore")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise TaskOutputError("'riskScore' must be a number between 0 and 1")
    raw = obj.get("categories") or []
    categories = [c.upper() for c in raw if isinstance(c, str) and c.upper() in CATEGORIES] if isinstance(raw, list) else []
    return {"riskScore": round(float(score), 2), "categories": list(dict.fromkeys(categories)) or ["NONE"],
            "rationale": text_field(obj, "rationale", 400, required=False)}


def case_payload(detail: dict) -> dict:
    case = detail.get("moderationCase") or {}
    target = case.get("target")
    if not target:
        raise CaseSkipped("The reported content no longer exists")
    if target.get("deleted"):
        raise CaseSkipped("The reported content was deleted")
    reasons = Counter(r.get("reason") for r in detail.get("recentReports") or [] if r.get("reason"))
    return {
        "contentType": case.get("targetType"),
        "title": truncate(target.get("title"), 300),
        "text": truncate(target.get("excerpt"), 1000),
        "rating": target.get("rating"),
        "reportCount": case.get("reportCount"),
        "reportReasons": dict(reasons),
        # Reporter ids and the author's name are deliberately not sent.
        "reportDetails": [truncate(r.get("details"), 300) for r in detail.get("recentReports") or [] if r.get("details")][:10],
    }


async def score_case(core: CoreClient, model: ChatModel, usage: Usage, token: str, case_id: str) -> dict:
    detail = (await core.get(f"/api/admin/moderation/cases/{case_id}", token=token)).get("data") or {}
    score = await ask_json(model, usage, _SYSTEM, _FORMAT, case_payload(detail), validate_score)
    stored = (await core.put(f"/api/admin/moderation/cases/{case_id}/risk", {"riskScore": score["riskScore"]}, token)).get("data") or {}
    return {"caseId": case_id, "status": "SCORED", **score, "storedRiskScore": stored.get("riskScore")}


async def pick_unscored_cases(core: CoreClient, token: str, limit: int) -> list[str]:
    body = await core.get("/api/admin/moderation/cases",
                          params={"status": "OPEN", "size": 100, "sort": "lastReportedAt,desc"}, token=token)
    return [str(c["id"]) for c in body.get("data") or [] if c.get("id") and c.get("riskScore") is None][:limit]


async def score_cases(core: CoreClient, model: ChatModel, usage: Usage, token: str, case_ids: list[str]) -> dict:
    """Scores cases one by one; a failure on one case does not lose the others. Provider quota stops the batch."""
    results = []
    for index, case_id in enumerate(case_ids):
        try:
            results.append(await score_case(core, model, usage, token, case_id))
        except CaseSkipped as exc:
            results.append({"caseId": case_id, "status": "SKIPPED", "reason": str(exc)})
        except TaskOutputError:
            results.append({"caseId": case_id, "status": "FAILED", "reason": "The model returned an unusable score"})
        except CoreError as exc:
            results.append({"caseId": case_id, "status": "FAILED",
                            "reason": "Case not found" if exc.status == 404 else f"Rejected by Brewview: {exc.message}"[:200]})
        except LlmRateLimited:
            if not results:
                raise
            results.extend({"caseId": c, "status": "NOT_SCORED", "reason": "Provider quota reached, retry later"}
                           for c in case_ids[index:])
            break
        except CoreUnavailable:
            if not results:
                raise
            results.extend({"caseId": c, "status": "NOT_SCORED", "reason": "Brewview service unavailable"} for c in case_ids[index:])
            break
    counts = Counter(r["status"] for r in results)
    return {"results": results, "scored": counts.get("SCORED", 0), "skipped": counts.get("SKIPPED", 0),
            "failed": counts.get("FAILED", 0) + counts.get("NOT_SCORED", 0)}
