import time
import uuid

from fastapi import APIRouter, Depends, Query, Request

from app.agent.loop import run_agent
from app.agent.prompts import system_prompt
from app.agent.tools import ToolContext
from app.auth import CurrentUser, current_user
from app.db import repository as repo
from app.errors import AppError
from app.llm import LlmNotConfigured, LlmRateLimited, LlmUnavailable
from app.schemas import ApiResponse, ChatRequest, ChatResponse, ConversationResponse, MessageResponse, ToolCallSummary

router = APIRouter(prefix="/v1", tags=["chat"])

def _not_found() -> AppError:
    return AppError(404, "CONVERSATION_NOT_FOUND", "Conversation not found")


@router.post("/chat", response_model=ApiResponse[ChatResponse], response_model_by_alias=True)
async def chat(body: ChatRequest, request: Request, user: CurrentUser = Depends(current_user)):
    state = request.app.state
    if not state.limiter.allow(user.username):
        raise AppError(429, "RATE_LIMITED", "Too many messages, please wait a moment")

    async with state.sessionmaker() as session:
        if body.conversation_id:
            conversation = await repo.find_conversation(session, body.conversation_id, user.username)
            if conversation is None:
                raise _not_found()
        else:
            conversation = await repo.create_conversation(session, user.username, body.message)
        history = await repo.recent_history(session, conversation.id, state.settings.agent_history_messages)
        await repo.add_user_message(session, conversation.id, body.message)
        await session.commit()
        conversation_id = conversation.id

    started = time.perf_counter()
    try:
        result = await run_agent(
            model=state.model,
            registry=state.registry,
            ctx=ToolContext(user=user, core=state.core, rag=state.rag,
                            location=(body.location.lat, body.location.lng) if body.location else None),
            system_prompt=system_prompt(has_location=body.location is not None, has_semantic_search=state.rag.enabled),
            history=history,
            user_message=body.message,
            max_steps=state.settings.agent_max_steps,
        )
    except LlmNotConfigured as exc:
        raise AppError(503, "LLM_NOT_CONFIGURED", "The assistant is not configured yet") from exc
    except LlmRateLimited as exc:
        raise AppError(429, "LLM_RATE_LIMITED", "The assistant is busy (provider quota), please retry later") from exc
    except LlmUnavailable as exc:
        raise AppError(503, "LLM_UNAVAILABLE", "The assistant is temporarily unavailable") from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    async with state.sessionmaker() as session:
        conversation = await repo.find_conversation(session, conversation_id, user.username)
        if conversation is None:  # deleted meanwhile
            raise _not_found()
        await repo.add_assistant_message(session, conversation, result, state.model.model_name, latency_ms)
        await session.commit()

    return ApiResponse(data=ChatResponse(
        conversation_id=conversation_id,
        reply=result.reply,
        tool_calls=[ToolCallSummary(name=t.name, ok=t.ok) for t in result.tool_traces],
        actions=result.actions,
    ))


@router.get("/conversations", response_model=ApiResponse[list[ConversationResponse]], response_model_by_alias=True)
async def conversations(request: Request, limit: int = Query(20, ge=1, le=100), user: CurrentUser = Depends(current_user)):
    async with request.app.state.sessionmaker() as session:
        rows = await repo.list_conversations(session, user.username, limit)
        return ApiResponse(data=[ConversationResponse.model_validate(c) for c in rows])


@router.get("/conversations/{conversation_id}/messages", response_model=ApiResponse[list[MessageResponse]],
            response_model_by_alias=True)
async def messages(conversation_id: uuid.UUID, request: Request, user: CurrentUser = Depends(current_user)):
    async with request.app.state.sessionmaker() as session:
        if await repo.find_conversation(session, conversation_id, user.username) is None:
            raise _not_found()
        rows = await repo.list_messages(session, conversation_id)
        return ApiResponse(data=[MessageResponse.model_validate(m) for m in rows])
