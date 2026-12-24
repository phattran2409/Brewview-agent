"""The agent loop, written by hand on purpose (no framework) so every step is visible:

    messages -> model -> tool calls? -> run tools -> append results -> model -> ... -> final answer

Bounded by max_steps model calls; when the budget runs out the model is asked once more, without
tools, to answer from what it already has.
"""

import time
from dataclasses import dataclass, field

from app.agent.tools import ToolContext, ToolOutcome, ToolRegistry
from app.llm import ChatModel, ChatTurn

MAX_TOOL_CALLS_PER_STEP = 5
MAX_ACTIONS = 3
FALLBACK_REPLY = "Xin lỗi, mình chưa trả lời được câu này. Bạn thử diễn đạt lại nhé."
_FINAL_NUDGE = "Đã hết lượt gọi tool. Hãy trả lời người dùng ngay bằng thông tin đã có, không gọi thêm tool."


@dataclass
class ToolTrace:
    name: str
    arguments: str
    ok: bool
    error: str | None
    latency_ms: int


@dataclass
class AgentResult:
    reply: str
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stopped_reason: str = "final"  # final | max_steps
    tool_traces: list[ToolTrace] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)  # cards for the client to confirm (never executed here)


async def run_agent(
    model: ChatModel,
    registry: ToolRegistry,
    ctx: ToolContext,
    system_prompt: str,
    history: list[dict],
    user_message: str,
    max_steps: int,
) -> AgentResult:
    messages: list[dict] = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": user_message}]
    result = AgentResult(reply=FALLBACK_REPLY)
    tools = registry.schemas(ctx)

    for _ in range(max_steps):
        turn = await _call(model, messages, tools, result)
        if not turn.tool_calls:
            result.reply = (turn.content or "").strip() or FALLBACK_REPLY
            return result

        messages.append({
            "role": "assistant",
            "content": turn.content,
            "tool_calls": [
                {**c.extra, "id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in turn.tool_calls
            ],
        })
        # Every tool_call id must get a tool message back, even the ones we refuse to run.
        for index, call in enumerate(turn.tool_calls):
            started = time.perf_counter()
            if index < MAX_TOOL_CALLS_PER_STEP:
                outcome = await registry.execute(call.name, call.arguments, ctx)
            else:
                outcome = ToolOutcome(False, error="Too many tool calls in one step; ask for fewer at a time")
            result.tool_traces.append(ToolTrace(call.name, call.arguments[:2000], outcome.ok, outcome.error,
                                                int((time.perf_counter() - started) * 1000)))
            if outcome.action is not None:
                # A newer card for the same kind of action replaces the older one.
                result.actions = [a for a in result.actions if a.get("type") != outcome.action.get("type")]
                result.actions = [*result.actions, outcome.action][-MAX_ACTIONS:]
            messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.to_message()})

    result.stopped_reason = "max_steps"
    turn = await _call(model, [*messages, {"role": "system", "content": _FINAL_NUDGE}], [], result)
    result.reply = (turn.content or "").strip() or FALLBACK_REPLY
    return result


async def _call(model: ChatModel, messages: list[dict], tools: list[dict], result: AgentResult) -> ChatTurn:
    turn = await model.complete(messages, tools)
    result.model_calls += 1
    result.prompt_tokens += turn.prompt_tokens or 0
    result.completion_tokens += turn.completion_tokens or 0
    return turn
