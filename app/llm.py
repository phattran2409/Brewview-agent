"""LLM access through the OpenAI-compatible Chat Completions API.

Gemini, Groq, OpenRouter and Ollama all expose this API, so switching provider is a matter of
LLM_BASE_URL / LLM_API_KEY / LLM_MODEL. The agent loop only depends on the ChatModel protocol.
"""

from dataclasses import dataclass, field
from typing import Protocol

import openai


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as produced by the model
    # Provider-specific fields of the tool call that must be sent back unchanged with the assistant message on the
    # next request. Gemini 2.5+/3 put a `thought_signature` in `extra_content` and reject the follow-up call
    # (400 "Function call is missing a thought_signature") when it is dropped.
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ChatTurn:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LlmUnavailable(Exception):
    pass


class LlmRateLimited(Exception):
    pass


class LlmNotConfigured(Exception):
    pass


class ChatModel(Protocol):
    model_name: str

    async def complete(self, messages: list[dict], tools: list[dict]) -> ChatTurn: ...


class OpenAICompatibleModel:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float, timeout: float):
        self.model_name = model
        self._temperature = temperature
        self._client = (
            openai.AsyncOpenAI(base_url=base_url or None, api_key=api_key or "not-set", timeout=timeout, max_retries=1)
            if model
            else None
        )

    async def complete(self, messages: list[dict], tools: list[dict]) -> ChatTurn:
        if self._client is None:
            raise LlmNotConfigured("LLM_MODEL is not set")
        kwargs: dict = {"model": self.model_name, "messages": messages, "temperature": self._temperature}
        if tools:
            kwargs["tools"] = tools
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise LlmRateLimited(str(exc)) from exc
        except openai.APIError as exc:
            raise LlmUnavailable(str(exc)) from exc
        if not response.choices:
            raise LlmUnavailable("Empty response from model")
        message = response.choices[0].message
        calls = [
            ToolCall(id=c.id or f"call_{i}", name=c.function.name, arguments=c.function.arguments or "{}",
                     extra={k: v for k, v in (c.model_extra or {}).items() if v is not None})
            for i, c in enumerate(message.tool_calls or [])
            if c.type == "function"
        ]
        usage = response.usage
        return ChatTurn(
            content=message.content,
            tool_calls=calls,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
