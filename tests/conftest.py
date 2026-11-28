from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from alpha_swarm.agents.ingestion import ingest
from alpha_swarm.graph import Deps
from alpha_swarm.models import DataBundle
from alpha_swarm.sources import FixtureTools, RecordedMarket, ToolCaller

T = TypeVar("T", bound=BaseModel)


class FakeLLM:
    """Returns scripted outputs per schema, in order. Records every prompt it was given."""

    name = "fake-llm"

    def __init__(self, scripted: dict[type[BaseModel], list[BaseModel | Exception]]) -> None:
        self.scripted = {k: list(v) for k, v in scripted.items()}
        self.prompts: list[tuple[str, str]] = []

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        self.prompts.append((schema.__name__, prompt))
        queue = self.scripted.get(schema)
        if not queue:
            raise RuntimeError(f"No scripted output for {schema.__name__}")
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(out, Exception):
            raise out
        assert isinstance(out, schema)
        return out


def fixture_deps(ticker: str, llm: Any = None, hook: Any = None, tools: Any = None) -> Deps:
    recorded = tools or FixtureTools.for_ticker(ticker)

    @asynccontextmanager
    async def factory() -> AsyncIterator[ToolCaller]:
        yield recorded

    return Deps(
        tools=factory,
        market=RecordedMarket(FixtureTools.for_ticker(ticker).meta["quote"]),
        llm=llm,
        as_of=date.fromisoformat(FixtureTools.for_ticker(ticker).meta["as_of"]),
        quant_hook=hook,
    )


async def bundle_for(ticker: str) -> DataBundle:
    fx = FixtureTools.for_ticker(ticker)
    return await ingest(
        ticker, fx, RecordedMarket(fx.meta["quote"]), date.fromisoformat(fx.meta["as_of"])
    )


@pytest.fixture
async def aapl() -> DataBundle:
    return await bundle_for("AAPL")


@pytest.fixture
async def intc() -> DataBundle:
    return await bundle_for("INTC")


def as_of(ticker: str = "AAPL") -> date:
    return date.fromisoformat(FixtureTools.for_ticker(ticker).meta["as_of"])
