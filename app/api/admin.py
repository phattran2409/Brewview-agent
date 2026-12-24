"""Admin AI assistants (ADMIN only): moderation risk scoring, advertisement review, analytics Q&A."""

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request

from app.agent.analytics_tools import ReportLog, analytics_prompt
from app.agent.loop import run_agent
from app.agent.tools import ToolContext
from app.auth import CurrentUser, require_roles
from app.errors import AppError
from app.rag.service import SyncInProgress
from app.schemas import AnalyticsQuestionRequest, ApiResponse, ModerationScoreRequest
from app.tasks import ads, moderation
from app.tasks.runtime import execute_task

router = APIRouter(prefix="/v1/admin", tags=["admin assistants"])
admin = require_roles("ADMIN")
ANALYTICS_MAX_STEPS = 5


@router.post("/moderation/score", response_model=ApiResponse[dict])
async def score_moderation(body: ModerationScoreRequest, request: Request, user: CurrentUser = Depends(admin)):
    """Scores open cases (given ids, or the newest unscored ones) and stores each advisory risk score in Core."""
    state = request.app.state

    async def work(usage):
        ids = [str(i) for i in body.case_ids] if body.case_ids else \
            await moderation.pick_unscored_cases(state.core, user.access_token, body.limit)
        ids = list(dict.fromkeys(ids))[:state.settings.moderation_score_batch_max]
        return await moderation.score_cases(state.core, state.model, usage, user.access_token, ids)

    return ApiResponse(data=await execute_task(request, user, "admin.moderation_score", None, work))


@router.post("/cafes/{cafe_id}/advertisement-requests/{ad_id}/review", response_model=ApiResponse[dict])
async def review_advertisement(cafe_id: uuid.UUID, ad_id: uuid.UUID, request: Request, user: CurrentUser = Depends(admin)):
    """Automatic checks plus an AI summary and a non-binding recommendation; the decision stays with the admin."""
    state = request.app.state
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    data = await execute_task(request, user, "admin.ad_review", str(ad_id), lambda usage: ads.review_advertisement(
        state.core, state.model, usage, user, str(cafe_id), str(ad_id), now))
    return ApiResponse(data=data)


@router.post("/rag/sync", response_model=ApiResponse[dict])
async def sync_semantic_index(request: Request, user: CurrentUser = Depends(admin)):
    """Re-indexes public cafe data for semantic search (unchanged documents are not re-embedded)."""
    state = request.app.state
    if not state.rag.enabled:
        raise AppError(503, "EMBEDDING_NOT_CONFIGURED", "Semantic search is not configured (EMBEDDING_MODEL)")

    async def work(_usage):
        try:
            return await state.rag.sync(state.core)
        except SyncInProgress as exc:
            raise AppError(409, "SYNC_IN_PROGRESS", "A sync is already running") from exc

    return ApiResponse(data=await execute_task(request, user, "admin.rag_sync", None, work))


@router.post("/analytics/ask", response_model=ApiResponse[dict])
async def ask_analytics(body: AnalyticsQuestionRequest, request: Request, user: CurrentUser = Depends(admin)):
    """Answers a question from whitelisted read-only reports; returns the answer and the reports it used.

    `reports[].period` is the range Core reported, so clients need not trust dates written in the answer.
    """
    state = request.app.state

    async def work(usage):
        log, prompt = ReportLog(state.analytics_registry), analytics_prompt()
        result = await run_agent(model=state.model, registry=log,
                                 ctx=ToolContext(user=user, core=state.core), system_prompt=prompt,
                                 history=[], user_message=body.question, max_steps=ANALYTICS_MAX_STEPS)
        usage.model_calls += result.model_calls
        usage.prompt_tokens += result.prompt_tokens
        usage.completion_tokens += result.completion_tokens
        return {"answer": result.reply,
                "reports": [{"name": t.name, "arguments": t.arguments, "ok": t.ok,
                             "period": log.period(t.name, t.arguments) if t.ok else None} for t in result.tool_traces],
                "warnings": log.warnings(result.reply, body.question, prompt, *(t.arguments for t in result.tool_traces)),
                "stoppedReason": result.stopped_reason}

    return ApiResponse(data=await execute_task(request, user, "admin.analytics", None, work))
