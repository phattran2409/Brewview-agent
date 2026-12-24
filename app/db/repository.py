import json
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentResult
from app.db.models import AiTaskRun, Conversation, Message, ToolCallLog, utcnow


async def find_conversation(session: AsyncSession, conversation_id: uuid.UUID, username: str) -> Conversation | None:
    conversation = await session.get(Conversation, conversation_id)
    # Another user's conversation is reported exactly like a missing one.
    return conversation if conversation and conversation.username == username else None


async def create_conversation(session: AsyncSession, username: str, first_message: str) -> Conversation:
    title = " ".join(first_message.split())[:80] or "Cuộc trò chuyện mới"
    conversation = Conversation(username=username, title=title)
    session.add(conversation)
    await session.flush()
    return conversation


async def recent_history(session: AsyncSession, conversation_id: uuid.UUID, limit: int) -> list[dict]:
    rows = (await session.scalars(
        select(Message).where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc()).limit(limit)
    )).all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)]


async def add_user_message(session: AsyncSession, conversation_id: uuid.UUID, content: str) -> Message:
    message = Message(conversation_id=conversation_id, role="user", content=content)
    session.add(message)
    await session.flush()
    return message


async def add_assistant_message(session: AsyncSession, conversation: Conversation, result: AgentResult,
                                model: str, latency_ms: int) -> Message:
    message = Message(
        conversation_id=conversation.id, role="assistant", content=result.reply, model=model,
        actions=json.dumps(result.actions, ensure_ascii=False) if result.actions else None,
        model_calls=result.model_calls, prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens, latency_ms=latency_ms,
    )
    session.add(message)
    await session.flush()
    for trace in result.tool_traces:
        session.add(ToolCallLog(message_id=message.id, name=trace.name, arguments=trace.arguments, ok=trace.ok,
                                error=(trace.error or None) and trace.error[:500], latency_ms=trace.latency_ms))
    conversation.updated_at = utcnow()
    return message


async def list_conversations(session: AsyncSession, username: str, limit: int) -> list[Conversation]:
    return list((await session.scalars(
        select(Conversation).where(Conversation.username == username)
        .order_by(Conversation.updated_at.desc()).limit(limit)
    )).all())


async def list_messages(session: AsyncSession, conversation_id: uuid.UUID) -> list[Message]:
    return list((await session.scalars(
        select(Message).where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )).all())


async def add_task_run(session: AsyncSession, **fields) -> AiTaskRun:
    run = AiTaskRun(**fields)
    session.add(run)
    await session.flush()
    return run
