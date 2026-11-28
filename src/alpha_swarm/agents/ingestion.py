"""Data Ingestion agent: pulls financials, filings and macro data over MCP, plus market prices.

Deterministic on purpose: which data to fetch is fixed, so there is nothing for a model to
get wrong. Every value becomes an Evidence item with an id the later agents must cite.
Failures become explicit gaps instead of stopping the run.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

from ..models import DataBundle, Evidence, SourceCall
from ..sources import MarketData, SourceError, ToolCaller

FILING_FORMS = ["8-K", "10-K", "10-Q"]
MACRO_SERIES = [("10y_treasury", 45), ("fed_funds", 120)]


def financials_args(ticker: str) -> dict[str, Any]:
    return {"company": ticker, "period": "annual", "years": 5}


def filings_args(ticker: str) -> dict[str, Any]:
    return {"company": ticker, "form_types": FILING_FORMS, "limit": 10}


def macro_args(alias: str, lookback_days: int, as_of: date) -> dict[str, Any]:
    return {"series": alias, "start": (as_of - timedelta(days=lookback_days)).isoformat()}


class _Builder:
    def __init__(self, ticker: str) -> None:
        self.bundle = DataBundle(ticker=ticker.upper())

    def add(self, **kwargs: Any) -> Evidence:
        ev = Evidence(id=f"E{len(self.bundle.evidence) + 1}", **kwargs)
        self.bundle.evidence.append(ev)
        return ev

    async def call(
        self, tools: ToolCaller, tool: str, args: dict[str, Any]
    ) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        try:
            out = await tools.call(tool, args)
        except (SourceError, OSError, RuntimeError) as exc:
            self.bundle.calls.append(
                SourceCall(
                    tool=tool,
                    arguments=args,
                    ok=False,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    error=str(exc)[:300],
                )
            )
            self.bundle.gaps.append(
                f"{tool}({args.get('series') or args.get('company')}) failed: {exc}"
            )
            return None
        urls = list((out.get("provenance") or {}).get("source_urls") or [])
        self.bundle.calls.append(
            SourceCall(
                tool=tool,
                arguments=args,
                ok=True,
                duration_ms=(time.perf_counter() - t0) * 1000,
                source_urls=urls,
            )
        )
        return out


async def ingest(ticker: str, tools: ToolCaller, market: MarketData, as_of: date) -> DataBundle:
    b = _Builder(ticker)
    tk = b.bundle.ticker

    fin = await b.call(tools, "get_company_financials", financials_args(tk))
    if fin:
        b.bundle.company_name = fin.get("company_name")
        b.bundle.cik = fin.get("cik")
        for f in fin.get("facts", []):
            if f.get("fiscal_period") not in (None, "FY") or f.get("fiscal_year") is None:
                continue
            key = f"{f['metric']}:FY{f['fiscal_year']}"
            if b.bundle.by_key(key):
                continue
            b.add(
                key=key,
                kind="xbrl_fact",
                label=f"{f['metric'].replace('_', ' ').capitalize()} FY{f['fiscal_year']}",
                value=float(f["value"]),
                unit=f.get("unit"),
                as_of=date.fromisoformat(str(f["period_end"])[:10]),
                source=f"SEC {f.get('form', '10-K')} {f.get('accession_number')}",
                url=f.get("source_url"),
                detail={
                    "metric": f["metric"],
                    "fiscal_year": int(f["fiscal_year"]),
                    "period_end": str(f["period_end"])[:10],
                    "concept": f.get("concept"),
                    "restated": bool(f.get("restated")),
                    "filed": str(f.get("filed"))[:10],
                    "form": f.get("form"),
                    "accession_number": f.get("accession_number"),
                },
            )
        for miss in fin.get("missing_metrics", []):
            b.bundle.gaps.append(
                f"No XBRL data for {miss['metric']} "
                f"(tried {', '.join(miss.get('concepts_tried', []))})"
            )

    filings = await b.call(tools, "search_sec_filings", filings_args(tk))
    for fl in (filings or {}).get("filings", []):
        desc = (fl.get("description") or "").strip()
        b.add(
            key=f"filing:{fl['accession_number']}",
            kind="filing",
            label=f"{fl['form']} filed {fl['filing_date']}" + (f": {desc}" if desc else ""),
            as_of=date.fromisoformat(str(fl["filing_date"])[:10]),
            source=f"SEC {fl['form']} {fl['accession_number']}",
            url=fl.get("document_url"),
            detail={"form": fl["form"], "description": desc, "report_date": fl.get("report_date")},
        )

    for alias, lookback in MACRO_SERIES:
        m = await b.call(tools, "get_macro_indicator", macro_args(alias, lookback, as_of))
        if not m:
            continue
        obs = [o for o in m.get("observations", []) if o.get("value") is not None]
        if not obs:
            b.bundle.gaps.append(f"FRED {m.get('series_id', alias)} had no recent observations")
            continue
        last = obs[-1]
        sid = m["series_id"]
        b.add(
            key=f"macro:{sid}",
            kind="macro",
            label=f"{m.get('title', sid)} (latest)",
            value=float(last["value"]),
            unit=m.get("units"),
            as_of=date.fromisoformat(str(last["date"])[:10]),
            source=f"FRED {sid}",
            url=f"https://fred.stlouisfed.org/series/{sid}",
            detail={"series_id": sid, "frequency": m.get("frequency")},
        )

    t0 = time.perf_counter()
    try:
        snap = market.snapshot(tk)
        b.add(
            key="market:price",
            kind="market",
            label=f"{tk} share price",
            value=snap.price,
            unit="USD/share",
            as_of=snap.as_of,
            source=snap.source,
            url=snap.url,
        )
        if snap.market_cap:
            b.add(
                key="market:market_cap",
                kind="market",
                label=f"{tk} market capitalisation",
                value=snap.market_cap,
                unit="USD",
                as_of=snap.as_of,
                source=snap.source,
                url=snap.url,
            )
        b.bundle.prices_synthetic = snap.history_synthetic
        prices = market.history(tk)
        b.bundle.prices = prices
        ev = b.add(
            key="market:prices_1y",
            kind="market",
            label=f"{tk} daily closes, {prices[0].date} to {prices[-1].date}"
            + (" (synthetic)" if snap.history_synthetic else ""),
            as_of=prices[-1].date,
            source="Synthetic price path ending at the recorded quote"
            if snap.history_synthetic
            else snap.source,
            url=None if snap.history_synthetic else snap.url,
            detail={"points": len(prices)},
        )
        b.bundle.prices_evidence_id = ev.id
        b.bundle.calls.append(
            SourceCall(
                tool="market_data",
                arguments={"ticker": tk},
                ok=True,
                duration_ms=(time.perf_counter() - t0) * 1000,
                source_urls=[snap.url] if snap.url else [],
            )
        )
    except SourceError as exc:
        b.bundle.calls.append(
            SourceCall(
                tool="market_data",
                arguments={"ticker": tk},
                ok=False,
                duration_ms=(time.perf_counter() - t0) * 1000,
                error=str(exc)[:300],
            )
        )
        b.bundle.gaps.append(f"Market data unavailable: {exc}")

    return b.bundle
