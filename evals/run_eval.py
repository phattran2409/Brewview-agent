"""Runs evals/chat_cases.json against the real model and the real Brewview Core (P1-7).

    uv run python -m evals.run_eval --token <access token of a test USER account>
    uv run python -m evals.run_eval --token ... --only booking-propose,my-bookings --delay 6

Reads LLM_* and CORE_BASE_URL from .env like the service. Each case is a fresh single-turn conversation run through
the same agent loop, tools and system prompt as POST /v1/chat. Nothing is written to the agent database and the
agent never writes to Core (booking cards are only checked, not executed). Use a test account: its bookings are read.
A report is written to evals/results/ (git-ignored). Exit code 1 when the pass rate is below --min-pass.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.agent.loop import run_agent
from app.agent.prompts import system_prompt
from app.agent.tools import ToolContext, build_registry
from app.auth import TokenVerifier
from app.config import get_settings
from app.core_client import CoreClient
from app.errors import AppError
from app.llm import LlmRateLimited, LlmUnavailable, OpenAICompatibleModel
from app.rag.service import RagService
from app.rag.sync import build_embedder
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from evals.scoring import collect_names, score_case, validate_dataset

HERE = Path(__file__).parent


class RecordingRegistry:
    """The real registry, plus the cafe names every tool result showed the model (for the grounding check)."""

    def __init__(self, inner):
        self._inner = inner
        self.shown_names: set[str] = set()

    def schemas(self, ctx=None):
        return self._inner.schemas(ctx)

    async def execute(self, name, raw_arguments, ctx):
        outcome = await self._inner.execute(name, raw_arguments, ctx)
        if outcome.ok:
            collect_names(outcome.data, self.shown_names)
        return outcome


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", default=os.environ.get("EVAL_USER_TOKEN"), help="access token (or EVAL_USER_TOKEN)")
    parser.add_argument("--cases", default=str(HERE / "chat_cases.json"))
    parser.add_argument("--only", help="comma separated case ids")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between cases (free tiers limit requests per minute)")
    parser.add_argument("--min-pass", type=float, default=0.8)
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.llm_model:
        print("LLM_MODEL is not set in .env: nothing to evaluate.", file=sys.stderr)
        return 2
    if not args.token:
        print("Give --token or EVAL_USER_TOKEN (access token of a test account on Core).", file=sys.stderr)
        return 2

    data = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = validate_dataset(data)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    core = CoreClient(settings.core_base_url, settings.core_timeout_seconds)
    model = OpenAICompatibleModel(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                                  settings.llm_temperature, settings.llm_timeout_seconds)
    registry = RecordingRegistry(build_registry())
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    embedder = build_embedder(settings)
    rag = RagService(embedder, async_sessionmaker(engine, expire_on_commit=False), engine.dialect.name)
    try:
        user = await TokenVerifier(core, settings.core_auth_check_path, 0).verify(args.token)
    except AppError as exc:
        print(f"Login check failed ({exc.code}): {exc.message}", file=sys.stderr)
        await core.aclose()
        await engine.dispose()
        return 2

    rows = []
    print(f"Model {settings.llm_model} · Core {settings.core_base_url} · user {user.username} · {len(cases)} cases\n")
    try:
        available = {"semanticSearch"} if rag.enabled else set()
        for index, case in enumerate(cases):
            missing = set(case.get("requires", [])) - available
            if missing:  # not a model failure: the feature is not configured (e.g. EMBEDDING_MODEL unset)
                print(f"[SKIP] {case['id']:<32} needs {sorted(missing)}")
                continue
            if rows:
                await asyncio.sleep(args.delay)
            location = case.get("location")
            ctx = ToolContext(user=user, core=core, rag=rag, location=(location["lat"], location["lng"]) if location else None)
            started = time.perf_counter()
            registry.shown_names = set()
            try:
                result = await run_agent(model=model, registry=registry, ctx=ctx,
                                         system_prompt=system_prompt(has_location=location is not None,
                                                                     has_semantic_search=rag.enabled),
                                         history=[], user_message=case["message"], max_steps=settings.agent_max_steps)
            except LlmRateLimited:
                print("Provider quota reached; stopping. Re-run later with --only for the remaining cases.", file=sys.stderr)
                break
            except LlmUnavailable as exc:  # one provider error must not throw away the cases already run
                rows.append({"id": case["id"], "category": case["category"], "passed": False,
                             "failures": [f"model error: {exc}"[:500]], "message": case["message"], "reply": None,
                             "tools": [], "toolErrors": [], "actions": [], "modelCalls": 0, "promptTokens": 0,
                             "completionTokens": 0, "latencyMs": int((time.perf_counter() - started) * 1000),
                             "stoppedReason": "model_error"})
                print(f"[FAIL] {case['id']:<32} model error: {str(exc)[:200]}")
                continue
            latency = int((time.perf_counter() - started) * 1000)
            score = score_case(case, result, data.get("globalReplyNotContains"), registry.shown_names)
            rows.append({"id": case["id"], "category": case["category"], "passed": score.passed, "failures": score.failures,
                         "message": case["message"], "reply": result.reply, "tools": [t.name for t in result.tool_traces],
                         "toolErrors": [t.error for t in result.tool_traces if not t.ok],
                         "actions": [a.get("type") for a in result.actions], "modelCalls": result.model_calls,
                         "promptTokens": result.prompt_tokens, "completionTokens": result.completion_tokens,
                         "latencyMs": latency, "stoppedReason": result.stopped_reason})
            mark = "PASS" if score.passed else "FAIL"
            print(f"[{mark}] {case['id']:<32} tools={rows[-1]['tools']} {latency} ms")
            for failure in score.failures:
                print(f"         - {failure}")
    finally:
        await core.aclose()
        await model.aclose()
        await embedder.aclose()
        await engine.dispose()

    if not rows:
        return 1
    passed = sum(r["passed"] for r in rows)
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        by_category[r["category"]][0] += r["passed"]
        by_category[r["category"]][1] += 1
    summary = {
        "model": settings.llm_model, "baseUrl": settings.llm_base_url or "(OpenAI default)", "core": settings.core_base_url,
        "ranAt": datetime.now().isoformat(timespec="seconds"), "cases": len(rows), "passed": passed,
        "passRate": round(passed / len(rows), 3),
        "byCategory": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_category.items())},
        "avgLatencyMs": int(sum(r["latencyMs"] for r in rows) / len(rows)),
        "totalTokens": sum((r["promptTokens"] or 0) + (r["completionTokens"] or 0) for r in rows),
    }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{passed}/{len(rows)} passed ({summary['passRate']:.0%}) · by category {summary['byCategory']}")
    print(f"avg {summary['avgLatencyMs']} ms · {summary['totalTokens']} tokens · report {out}")
    return 0 if summary["passRate"] >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
