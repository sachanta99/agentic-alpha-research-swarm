"""Upstream data: fin-edgar-mcp-server over MCP, Yahoo Finance prices, and offline fixtures."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from typing import Any, Protocol

from .config import Settings
from .models import PricePoint


class SourceError(Exception):
    """An upstream call failed; the message is safe to show and to log."""


class ToolCaller(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class MarketSnapshot:
    price: float
    as_of: date
    market_cap: float | None
    shares: float | None
    currency: str | None
    source: str
    url: str | None
    history_synthetic: bool = False


class MarketData(Protocol):
    def snapshot(self, ticker: str) -> MarketSnapshot: ...

    def history(self, ticker: str, days: int = 365) -> list[PricePoint]: ...


# ---------- fin-edgar over MCP ----------


class FinEdgarMCP:
    """A live MCP client session with fin-edgar-mcp-server (stdio)."""

    def __init__(self, session: Any) -> None:
        self._session = session

    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._session.call_tool(tool, arguments)
        text = " ".join(getattr(c, "text", "") for c in result.content).strip()
        if result.isError:
            raise SourceError(text or f"{tool} failed")
        if isinstance(result.structuredContent, dict):
            return dict(result.structuredContent)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise SourceError(f"{tool} returned non-JSON content") from exc
        if not isinstance(data, dict):
            raise SourceError(f"{tool} returned unexpected content")
        return data


@asynccontextmanager
async def open_fin_edgar(settings: Settings) -> AsyncIterator[FinEdgarMCP]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command, args = settings.fin_edgar_command()
    # The server reads its own secrets (FRED key, SEC contact) from its .env; pass the parent
    # environment through so PATH and friends work, but nothing of ours is added.
    params = StdioServerParameters(command=command, args=args, env=dict(os.environ))
    async with AsyncExitStack() as stack:
        errlog = stack.enter_context(open(os.devnull, "w"))  # noqa: SIM115
        read, write = await stack.enter_async_context(stdio_client(params, errlog=errlog))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        yield FinEdgarMCP(session)


# ---------- Yahoo Finance ----------


class YFinanceMarket:
    """Prices from Yahoo Finance via yfinance (unofficial; fine for research demos)."""

    def snapshot(self, ticker: str) -> MarketSnapshot:
        import yfinance as yf

        try:
            fi = yf.Ticker(ticker).fast_info
            price = float(fi["lastPrice"])
            mcap = fi.get("marketCap")
            shares = fi.get("shares")
            currency = fi.get("currency")
        except Exception as exc:  # yfinance raises many types
            raise SourceError(f"Yahoo Finance quote failed for {ticker}: {exc}") from exc
        if not math.isfinite(price) or price <= 0:
            raise SourceError(f"Yahoo Finance returned no price for {ticker}")
        return MarketSnapshot(
            price=price,
            as_of=date.today(),
            market_cap=float(mcap) if mcap else None,
            shares=float(shares) if shares else None,
            currency=str(currency) if currency else None,
            source="Yahoo Finance (yfinance)",
            url=f"https://finance.yahoo.com/quote/{ticker}",
        )

    def history(self, ticker: str, days: int = 365) -> list[PricePoint]:
        import yfinance as yf

        try:
            df = yf.Ticker(ticker).history(period=f"{days}d", auto_adjust=True)
        except Exception as exc:
            raise SourceError(f"Yahoo Finance history failed for {ticker}: {exc}") from exc
        points = [
            PricePoint(date=idx.date(), close=float(row["Close"]))
            for idx, row in df.iterrows()
            if math.isfinite(float(row["Close"]))
        ]
        if len(points) < 30:
            raise SourceError(f"Yahoo Finance returned too little history for {ticker}")
        return points


# ---------- offline fixtures ----------


def fixture_path(ticker: str) -> Path:
    return Path(str(resources.files("alpha_swarm") / "fixtures" / f"{ticker.lower()}.json"))


def available_fixtures() -> list[str]:
    folder = Path(str(resources.files("alpha_swarm") / "fixtures"))
    return sorted(p.stem.upper() for p in folder.glob("*.json"))


def call_key(tool: str, arguments: dict[str, Any]) -> str:
    return f"{tool} {json.dumps(arguments, sort_keys=True, default=str)}"


class FixtureTools:
    """Replays tool results recorded from a real fin-edgar session (see scripts/record_fixture.py)."""

    def __init__(self, recorded: dict[str, Any]) -> None:
        self._calls: dict[str, dict[str, Any]] = recorded["calls"]
        self.meta: dict[str, Any] = recorded.get("meta", {})

    @classmethod
    def for_ticker(cls, ticker: str) -> FixtureTools:
        path = fixture_path(ticker)
        if not path.is_file():
            raise SourceError(
                f"No offline fixture for {ticker}. Available: {', '.join(available_fixtures())}"
            )
        return cls(json.loads(path.read_text(encoding="utf-8")))

    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        key = call_key(tool, arguments)
        if key not in self._calls:
            raise SourceError(f"No recorded result for {key}")
        entry = self._calls[key]
        if "error" in entry:
            raise SourceError(str(entry["error"]))
        return dict(entry["result"])


class RecordedMarket:
    """Offline market data: one real recorded quote, plus a synthetic 1-year price path that ends
    at that quote. The path is labelled synthetic everywhere it appears."""

    def __init__(self, quote: dict[str, Any], seed: int = 7) -> None:
        self.quote = quote
        self.seed = seed

    def snapshot(self, ticker: str) -> MarketSnapshot:
        q = self.quote
        return MarketSnapshot(
            price=float(q["price"]),
            as_of=date.fromisoformat(q["as_of"]),
            market_cap=float(q["market_cap"]) if q.get("market_cap") else None,
            shares=float(q["shares"]) if q.get("shares") else None,
            currency=q.get("currency"),
            source=f"Yahoo Finance quote recorded {q['as_of']}",
            url=f"https://finance.yahoo.com/quote/{ticker}",
            history_synthetic=True,
        )

    def history(self, ticker: str, days: int = 365) -> list[PricePoint]:
        rng = random.Random(f"{self.seed}:{ticker}")
        end = date.fromisoformat(self.quote["as_of"])
        self.anchor_price = float(self.quote["price"])
        n = int(days * 252 / 365)
        rets = [rng.gauss(0.0004, 0.016) for _ in range(n)]
        price = self.anchor_price
        closes = [price]
        for r in reversed(rets[1:]):
            price = price / math.exp(r)
            closes.append(price)
        closes.reverse()
        out, d = [], end
        dates: list[date] = []
        while len(dates) < len(closes):
            if d.weekday() < 5:
                dates.append(d)
            d -= timedelta(days=1)
        dates.reverse()
        for dt, c in zip(dates, closes, strict=True):
            out.append(PricePoint(date=dt, close=round(c, 2)))
        return out
