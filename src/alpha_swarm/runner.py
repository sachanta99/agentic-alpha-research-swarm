"""Assemble dependencies, run the graph with progress callbacks, and save the run."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .graph import Deps, SwarmState, build_graph, mermaid
from .llm import LLM, AnthropicLLM
from .sources import (
    FixtureTools,
    RecordedMarket,
    SourceError,
    ToolCaller,
    YFinanceMarket,
    open_fin_edgar,
)


def make_llm(settings: Settings, enabled: bool) -> LLM | None:
    if not enabled or not settings.anthropic_api_key:
        return None
    return AnthropicLLM(settings.anthropic_api_key, settings.model)


def make_deps(ticker: str, *, offline: bool, settings: Settings, use_llm: bool = True) -> Deps:
    llm = make_llm(settings, use_llm)
    if offline:
        recorded = FixtureTools.for_ticker(ticker)

        @asynccontextmanager
        async def fixture_tools() -> AsyncIterator[ToolCaller]:
            yield recorded

        quote = recorded.meta.get("quote")
        if not quote:
            raise SourceError(f"The {ticker} fixture has no recorded quote; re-record it.")
        return Deps(
            tools=fixture_tools,
            market=RecordedMarket(quote),
            llm=llm,
            as_of=date.fromisoformat(recorded.meta.get("as_of", "2026-11-27")),
        )
    settings.fin_edgar_command()  # fail now, with a clear message, not mid-run
    return Deps(
        tools=lambda: open_fin_edgar(settings),
        market=YFinanceMarket(),
        llm=llm,
        as_of=date.today(),
    )


OnUpdate = Callable[[str, dict[str, Any]], None]


async def run_swarm(ticker: str, deps: Deps, on_update: OnUpdate | None = None) -> SwarmState:
    graph = build_graph(deps)
    state: dict[str, Any] = {"ticker": ticker.upper(), "trace": []}
    async for chunk in graph.astream({"ticker": ticker.upper()}, stream_mode="updates"):
        for node, update in chunk.items():
            for k, v in (update or {}).items():
                if k == "trace":
                    state["trace"] = state["trace"] + list(v)
                else:
                    state[k] = v
            if on_update is not None:
                on_update(node, update or {})
    return state  # type: ignore[return-value]


def save_run(state: SwarmState, out_root: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / f"{state['ticker']}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "memo.md").write_text(state["memo"].markdown, encoding="utf-8")
    run = {
        "ticker": state["ticker"],
        "bundle": state["bundle"].model_dump(mode="json"),
        "quant": state["quant"].model_dump(mode="json"),
        "audit": state["audit"].model_dump(mode="json"),
        "memo": state["memo"].model_dump(mode="json", exclude={"markdown"}),
        "trace": [t.model_dump(mode="json") for t in state["trace"]],
    }
    (out / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    (out / "graph.mmd").write_text(mermaid(), encoding="utf-8")
    return out
