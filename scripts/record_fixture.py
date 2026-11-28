"""Record the exact fin-edgar MCP calls the ingestion agent makes, for offline runs and tests.

    FIN_EDGAR_DIR=/path/to/fin-edgar-mcp-server uv run python scripts/record_fixture.py AAPL MSFT

SEC EDGAR and FRED data are public. From Yahoo Finance only a single quote (last price, market
cap) is recorded; offline runs pair it with a clearly labelled synthetic 1-year price path.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from alpha_swarm.agents.ingestion import MACRO_SERIES, filings_args, financials_args, macro_args
from alpha_swarm.config import Settings
from alpha_swarm.sources import SourceError, YFinanceMarket, call_key, open_fin_edgar

OUT = Path(__file__).resolve().parents[1] / "src" / "alpha_swarm" / "fixtures"


async def record(tickers: list[str]) -> None:
    settings = Settings.from_env()
    as_of = date.today()
    OUT.mkdir(parents=True, exist_ok=True)
    async with open_fin_edgar(settings) as tools:
        for tk in tickers:
            calls: dict[str, Any] = {}
            plan = [
                ("get_company_financials", financials_args(tk)),
                ("search_sec_filings", filings_args(tk)),
                *(("get_macro_indicator", macro_args(a, d, as_of)) for a, d in MACRO_SERIES),
            ]
            for tool, args in plan:
                try:
                    calls[call_key(tool, args)] = {"result": await tools.call(tool, args)}
                except SourceError as exc:
                    calls[call_key(tool, args)] = {"error": str(exc)}
            snap = YFinanceMarket().snapshot(tk)
            quote = {
                "price": round(snap.price, 2),
                "as_of": snap.as_of.isoformat(),
                "market_cap": snap.market_cap,
                "shares": snap.shares,
                "currency": snap.currency,
            }
            blob = json.dumps(
                {
                    "meta": {
                        "ticker": tk,
                        "as_of": as_of.isoformat(),
                        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "source": "fin-edgar-mcp-server (SEC EDGAR, FRED); quote from Yahoo Finance",
                        "quote": quote,
                    },
                    "calls": calls,
                },
                indent=1,
                default=str,
            )
            if "api_key" in blob:
                raise SystemExit("Refusing to write a fixture containing 'api_key'")
            (OUT / f"{tk.lower()}.json").write_text(blob + "\n", encoding="utf-8")
            print(f"recorded {tk}: {len(calls)} calls")


if __name__ == "__main__":
    asyncio.run(record([t.upper() for t in sys.argv[1:]] or ["AAPL"]))
