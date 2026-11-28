"""Typed state passed between the agents. Every number carries an id that can be cited."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

EvidenceKind = Literal["xbrl_fact", "filing", "macro", "market"]
Unit = Literal["USD", "USD/share", "pct", "ratio", "x", "count"]
Severity = Literal["high", "medium", "low", "info"]
Stance = Literal["constructive", "neutral", "cautious"]


class Evidence(BaseModel):
    """One sourced input: an XBRL fact, a filing, a macro reading or a market quote."""

    id: str = Field(description="Citation id, e.g. 'E7'.")
    key: str = Field(description="Lookup key, e.g. 'revenue:FY2026' or 'market:price'.")
    kind: EvidenceKind
    label: str
    value: float | None = None
    unit: str | None = None
    as_of: date | None = None
    source: str = Field(description="Human-readable origin, e.g. 'SEC 10-K 0000320193-26-000026'.")
    url: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class PricePoint(BaseModel):
    date: date
    close: float


class SourceCall(BaseModel):
    """One upstream call made by the ingestion agent, for the audit trail."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    duration_ms: float
    source_urls: list[str] = Field(default_factory=list)
    error: str | None = None


class DataBundle(BaseModel):
    ticker: str
    company_name: str | None = None
    cik: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    prices: list[PricePoint] = Field(default_factory=list)
    prices_evidence_id: str | None = None
    prices_synthetic: bool = False
    calls: list[SourceCall] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list, description="Data that could not be obtained.")

    def by_key(self, key: str) -> Evidence | None:
        return next((e for e in self.evidence if e.key == key), None)

    def by_id(self, eid: str) -> Evidence | None:
        return next((e for e in self.evidence if e.id == eid), None)

    def fiscal_years(self, metric: str) -> list[int]:
        """Fiscal years available for an XBRL metric, newest first."""
        years = {
            int(e.detail["fiscal_year"])
            for e in self.evidence
            if e.kind == "xbrl_fact" and e.detail.get("metric") == metric
        }
        return sorted(years, reverse=True)


class QuantMetric(BaseModel):
    """A metric computed in Python. `expr` re-derives `value` from the cited evidence."""

    id: str = Field(description="Citation id, e.g. 'M3'.")
    name: str
    label: str
    value: float | None
    unit: Unit
    formula: str = Field(description="Plain-language formula.")
    expr: str | None = Field(
        default=None, description="Arithmetic over evidence ids, e.g. 'E3 / E1 - 1'."
    )
    inputs: list[str] = Field(default_factory=list, description="Evidence ids used.")
    period: str | None = None
    note: str | None = None


class ThesisPoint(BaseModel):
    claim: str = Field(description="One bullish claim. Cite ids inline like [M2] or [E5].")
    citations: list[str] = Field(description="Ids of metrics or evidence backing the claim.")


class BullThesis(BaseModel):
    summary: str = Field(description="One-sentence bull case, with inline citations.")
    points: list[ThesisPoint] = Field(min_length=1, max_length=6)


class QuantReport(BaseModel):
    metrics: list[QuantMetric]
    thesis: BullThesis
    pass_number: int = 1
    thesis_author: str = "template"
    llm_errors: list[str] = Field(default_factory=list, description="Model failures, if any.")

    def by_id(self, mid: str) -> QuantMetric | None:
        return next((m for m in self.metrics if m.id == mid), None)

    def by_name(self, name: str) -> QuantMetric | None:
        return next((m for m in self.metrics if m.name == name), None)


class RiskFlag(BaseModel):
    severity: Severity
    category: str = Field(description="e.g. 'verification', 'leverage', 'data_gap'.")
    finding: str
    citations: list[str] = Field(default_factory=list)


class Verification(BaseModel):
    metric_id: str
    ok: bool
    reported: float | None
    recomputed: float | None
    method: Literal["expr", "independent", "skipped"]
    reason: str | None = None


PointVerdict = Literal["supported", "overstated", "unsupported"]


class PointReview(BaseModel):
    point_index: int = Field(description="0-based index into the bull thesis points.")
    verdict: PointVerdict
    reason: str = Field(description="Why, with inline citations.")
    citations: list[str] = Field(default_factory=list)


class Counterpoint(BaseModel):
    claim: str = Field(description="One bearish or risk claim with inline citations.")
    citations: list[str]


class ThesisChallenge(BaseModel):
    reviews: list[PointReview]
    counterpoints: list[Counterpoint] = Field(max_length=6)


class AuditReport(BaseModel):
    verifications: list[Verification]
    flags: list[RiskFlag]
    challenge: ThesisChallenge
    challenge_author: str = "template"
    llm_errors: list[str] = Field(default_factory=list, description="Model failures, if any.")
    send_back: list[str] = Field(
        default_factory=list, description="Metric ids the quant agent must recompute."
    )
    unverified: list[str] = Field(
        default_factory=list, description="Metric ids that never verified; barred from the memo."
    )

    @property
    def verified_ids(self) -> set[str]:
        return {v.metric_id for v in self.verifications if v.ok}


class MemoSection(BaseModel):
    heading: str
    body: str = Field(description="Markdown prose. Cite every figure inline like [M2] or [E5].")


class MemoDraft(BaseModel):
    title: str
    stance: Stance
    stance_rationale: str = Field(description="One or two sentences, with citations.")
    sections: list[MemoSection] = Field(min_length=3, max_length=8)


class GuardIssue(BaseModel):
    kind: Literal["unknown_citation", "unverified_citation", "ungrounded_number", "uncited"]
    where: str
    detail: str


class Memo(BaseModel):
    draft: MemoDraft
    author: str
    attempts: int
    llm_errors: list[str] = Field(default_factory=list, description="Model failures, if any.")
    guard_issues_fixed: list[GuardIssue] = Field(
        default_factory=list, description="Issues the guard caught in rejected drafts."
    )
    markdown: str = ""


class TraceEvent(BaseModel):
    node: str
    started_at: datetime
    duration_ms: float
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)
