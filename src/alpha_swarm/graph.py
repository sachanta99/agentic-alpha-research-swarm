"""The LangGraph pipeline: ingest -> quant -> audit -> (back to quant | memo)."""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents.auditor import run_audit
from .agents.ingestion import ingest
from .agents.memo import write_memo
from .agents.quant import QuantHook, run_quant
from .llm import LLM
from .models import AuditReport, DataBundle, Memo, QuantReport, TraceEvent
from .sources import MarketData, ToolCaller

NODES = ("ingest", "quant", "audit", "memo")


class SwarmState(TypedDict, total=False):
    ticker: str
    bundle: DataBundle
    quant: QuantReport
    audit: AuditReport
    memo: Memo
    trace: Annotated[list[TraceEvent], operator.add]


@dataclass
class Deps:
    tools: Callable[[], AbstractAsyncContextManager[ToolCaller]]
    market: MarketData
    llm: LLM | None
    as_of: date
    quant_hook: QuantHook | None = None


def _event(node: str, t0: float, started: datetime, summary: str, **detail: Any) -> TraceEvent:
    return TraceEvent(
        node=node,
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000,
        summary=summary,
        detail=detail,
    )


def build_graph(deps: Deps) -> Any:
    async def ingest_node(state: SwarmState) -> SwarmState:
        t0, started = time.perf_counter(), datetime.now(UTC)
        async with deps.tools() as tools:
            bundle = await ingest(state["ticker"], tools, deps.market, deps.as_of)
        ok = sum(c.ok for c in bundle.calls)
        return {
            "bundle": bundle,
            "trace": [
                _event(
                    "ingest",
                    t0,
                    started,
                    f"{len(bundle.evidence)} evidence items from {ok}/{len(bundle.calls)} calls; "
                    f"{len(bundle.gaps)} gap(s)",
                    calls=[c.model_dump(mode="json") for c in bundle.calls],
                    gaps=bundle.gaps,
                )
            ],
        }

    def quant_node(state: SwarmState) -> SwarmState:
        t0, started = time.perf_counter(), datetime.now(UTC)
        prev = state.get("quant")
        pass_number = prev.pass_number + 1 if prev else 1
        report = run_quant(state["bundle"], deps.llm, pass_number, deps.quant_hook)
        computed = sum(m.value is not None for m in report.metrics)
        return {
            "quant": report,
            "trace": [
                _event(
                    "quant",
                    t0,
                    started,
                    f"pass {pass_number}: {computed}/{len(report.metrics)} metrics computed; "
                    f"thesis by {report.thesis_author}"
                    + (
                        f" (model failed: {report.llm_errors[0][:90]})" if report.llm_errors else ""
                    ),
                    pass_number=pass_number,
                    llm_errors=report.llm_errors,
                    recompute_requested=state["audit"].send_back if state.get("audit") else [],
                )
            ],
        }

    def audit_node(state: SwarmState) -> SwarmState:
        t0, started = time.perf_counter(), datetime.now(UTC)
        report = run_audit(state["bundle"], state["quant"], deps.llm, deps.as_of)
        failed = [v.metric_id for v in report.verifications if not v.ok]
        route = "back to quant" if report.send_back else "to memo"
        return {
            "audit": report,
            "trace": [
                _event(
                    "audit",
                    t0,
                    started,
                    f"{len(report.verified_ids)}/{len(report.verifications)} verified, "
                    f"{len(report.flags)} flag(s); {route}",
                    failed=failed,
                    send_back=report.send_back,
                    challenge_author=report.challenge_author,
                    llm_errors=report.llm_errors,
                )
            ],
        }

    def memo_node(state: SwarmState) -> SwarmState:
        t0, started = time.perf_counter(), datetime.now(UTC)
        memo = write_memo(state["bundle"], state["quant"], state["audit"], deps.llm)
        return {
            "memo": memo,
            "trace": [
                _event(
                    "memo",
                    t0,
                    started,
                    f"stance {memo.draft.stance}; by {memo.author} in {memo.attempts} attempt(s); "
                    f"guard caught {len(memo.guard_issues_fixed)} issue(s)",
                    guard_issues=[i.model_dump() for i in memo.guard_issues_fixed],
                    llm_errors=memo.llm_errors,
                )
            ],
        }

    def after_audit(state: SwarmState) -> Literal["quant", "memo"]:
        return "quant" if state["audit"].send_back else "memo"

    g = StateGraph(SwarmState)
    g.add_node("ingest", ingest_node)
    g.add_node("quant", quant_node)
    g.add_node("audit", audit_node)
    g.add_node("memo", memo_node)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "quant")
    g.add_edge("quant", "audit")
    g.add_conditional_edges("audit", after_audit, {"quant": "quant", "memo": "memo"})
    g.add_edge("memo", END)
    return g.compile()


MERMAID_LABELS = {
    "ingest": "Data Ingestion<br/>MCP: SEC EDGAR + FRED<br/>+ market prices",
    "quant": "Quant Analyst<br/>metrics in Python<br/>+ bull thesis",
    "audit": "Risk and Compliance Auditor<br/>re-derives every metric<br/>+ challenges thesis",
    "memo": "Memo Synthesizer<br/>number guard on<br/>every sentence",
}


def mermaid(active: str | None = None, done: tuple[str, ...] = ()) -> str:
    """Hand-written Mermaid of the graph (stable labels), optionally highlighting progress."""
    lines = [
        "flowchart LR",
        "  start([ticker]) --> ingest",
        *(f'  {n}["{MERMAID_LABELS[n]}"]' for n in NODES),
        "  ingest --> quant --> audit",
        "  audit -- verified --> memo",
        "  audit -. failed checks: recompute .-> quant",
        "  memo --> out([cited memo + audit trail])",
        "  classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d",
        "  classDef active fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:3px",
    ]
    if done:
        lines.append(f"  class {','.join(done)} done")
    if active:
        lines.append(f"  class {active} active")
    return "\n".join(lines)
