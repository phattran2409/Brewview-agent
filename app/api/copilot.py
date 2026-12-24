"""Owner Copilot endpoints (OWNER or ADMIN; Core decides per cafe whether the caller may manage it)."""

import uuid

from fastapi import APIRouter, Depends, Request

from app.auth import CurrentUser, require_roles
from app.schemas import ApiResponse, PostDraftRequest, ProfileSuggestionRequest, ReplySuggestionRequest
from app.tasks import copilot
from app.tasks.runtime import execute_task

router = APIRouter(prefix="/v1/copilot", tags=["owner copilot"])
owner = require_roles("OWNER", "ADMIN")


@router.post("/cafes/{cafe_id}/profile", response_model=ApiResponse[dict])
async def profile(cafe_id: uuid.UUID, body: ProfileSuggestionRequest, request: Request, user: CurrentUser = Depends(owner)):
    """Suggested description and feature tags, with UPDATE_CAFE_DESCRIPTION / SET_FEATURE_TAGS cards."""
    state = request.app.state
    data = await execute_task(request, user, "copilot.profile", str(cafe_id), lambda usage: copilot.suggest_profile(
        state.core, state.model, usage, user, str(cafe_id), body.notes, body.tone))
    return ApiResponse(data=data)


@router.post("/cafes/{cafe_id}/post-draft", response_model=ApiResponse[dict])
async def post_draft(cafe_id: uuid.UUID, body: PostDraftRequest, request: Request, user: CurrentUser = Depends(owner)):
    """A post draft with a CREATE_POST_DRAFT card (status DRAFT: private to the author until published).

    `warnings` tells the owner when a promotion named in the topic was left out because no active deal matches it."""
    state = request.app.state
    data = await execute_task(request, user, "copilot.post_draft", str(cafe_id), lambda usage: copilot.draft_post(
        state.core, state.model, usage, user, str(cafe_id), body.topic, body.tone))
    return ApiResponse(data=data)


@router.post("/reviews/{review_id}/reply-suggestion", response_model=ApiResponse[dict])
async def reply_suggestion(review_id: uuid.UUID, body: ReplySuggestionRequest, request: Request,
                           user: CurrentUser = Depends(owner)):
    """A reply for one review of the caller's cafe, with a REPLY_REVIEW card."""
    state = request.app.state
    data = await execute_task(request, user, "copilot.reply", str(review_id), lambda usage: copilot.suggest_reply(
        state.core, state.model, usage, user, str(review_id), body.tone))
    return ApiResponse(data=data)


@router.post("/cafes/{cafe_id}/review-insights", response_model=ApiResponse[dict])
async def review_insights(cafe_id: uuid.UUID, request: Request, user: CurrentUser = Depends(owner)):
    """Strengths, weaknesses and suggestions from the latest reviews, plus the number of unreplied reviews."""
    state = request.app.state
    data = await execute_task(request, user, "copilot.insights", str(cafe_id), lambda usage: copilot.review_insights(
        state.core, state.model, usage, user, str(cafe_id)))
    return ApiResponse(data=data)
