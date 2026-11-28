"""Number and citation guard for LLM-written text.

Every figure in a thesis or memo must (a) sit in a sentence that cites a source and (b) match,
at its displayed precision, a value from the evidence or a verified metric. Citations must
point at ids that exist, and metric citations must point at metrics the auditor verified.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import DataBundle, GuardIssue, QuantReport

CITATION_BLOCK = re.compile(r"\[((?:[ME]\d+)(?:\s*,\s*[ME]\d+)*)\]")
CITATION_ID = re.compile(r"[ME]\d+")

# Tokens that contain digits but are not figures.
_NOT_FIGURES = [
    re.compile(r"\[[^\]]*\]"),  # citation blocks
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\b(?:FY|Q[1-4]\s?)\d{2,4}\b", re.IGNORECASE),  # FY2026, Q3 2025
    re.compile(r"\bQ[1-4]\b"),
    re.compile(r"\b\d{1,2}-[KQ]\b"),  # 10-K, 8-K, 10-Q
    re.compile(r"\bItem\s+\d+\.\d+\b", re.IGNORECASE),  # 8-K items
    re.compile(r"\b\d{10}-\d{2}-\d{6}\b"),  # accession numbers
    re.compile(r"\bCIK\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:DGS|GS)\d+\b"),  # FRED ids like DGS10
    re.compile(r"\b(?:1y|3y|5y|10y|2y|1-year|3-year|5-year|10-year|2-year)\b", re.IGNORECASE),
]
FIGURE = re.compile(
    r"(?P<neg>[-−])?(?P<dollar>\$)?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"\s?(?P<suffix>%|x\b|T\b|B\b|bn\b|M\b|mn\b|trillion\b|billion\b|million\b)?",
    re.IGNORECASE,
)
_MULT = {
    "t": 1e12,
    "trillion": 1e12,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
}
SMALL_COUNT_MAX = 12  # bare integers up to this are treated as counts ("5 years", "3 flags")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[*])")


@dataclass
class Figure:
    text: str
    value: float
    is_pct: bool
    tolerance: float


@dataclass
class GuardContext:
    """What the text is allowed to say: values with units, and which ids exist."""

    values: list[tuple[float, str | None]] = field(default_factory=list)
    evidence_ids: set[str] = field(default_factory=set)
    metric_ids: set[str] = field(default_factory=set)
    verified_metric_ids: set[str] = field(default_factory=set)

    @classmethod
    def build(
        cls, bundle: DataBundle, quant: QuantReport | None, verified: Iterable[str] | None = None
    ) -> GuardContext:
        ctx = cls()
        for e in bundle.evidence:
            ctx.evidence_ids.add(e.id)
            if e.value is not None:
                ctx.values.append((e.value, e.unit))
        if quant is not None:
            ok = set(verified) if verified is not None else {m.id for m in quant.metrics}
            for m in quant.metrics:
                ctx.metric_ids.add(m.id)
                if m.id in ok:
                    ctx.verified_metric_ids.add(m.id)
                    if m.value is not None:
                        ctx.values.append((m.value, m.unit))
        return ctx


def extract_figures(text: str) -> list[Figure]:
    cleaned = text
    for pat in _NOT_FIGURES:
        cleaned = pat.sub(" ", cleaned)
    figures = []
    for m in FIGURE.finditer(cleaned):
        raw_num = m.group("num").replace(",", "")
        dec = m.group("dec") or ""
        suffix = (m.group("suffix") or "").lower()
        n = float(f"{raw_num}.{dec}" if dec else raw_num)
        is_year = not dec and not suffix and not m.group("dollar") and 1900 <= n <= 2100
        is_count = not dec and not suffix and not m.group("dollar") and n <= SMALL_COUNT_MAX
        if is_year or is_count:
            continue
        mult = _MULT.get(suffix, 1.0)
        step = 10.0 ** -len(dec)
        figures.append(
            Figure(
                text=m.group(0).strip(),
                value=n * mult,
                is_pct=suffix == "%",
                tolerance=0.5 * step * mult * 1.0001 + 1e-9,
            )
        )
    return figures


def figure_is_grounded(fig: Figure, values: Iterable[tuple[float, str | None]]) -> bool:
    for v, unit in values:
        targets: list[float] = []
        if fig.is_pct:
            if unit == "pct":
                targets.append(v * 100)
            elif unit == "Percent":
                targets.append(v)
        else:
            targets.append(v)
        for t in targets:
            if abs(fig.value - abs(t)) <= fig.tolerance:
                return True
    return False


def cited_ids(text: str) -> list[str]:
    return [i for block in CITATION_BLOCK.findall(text) for i in CITATION_ID.findall(block)]


def check_text(text: str, where: str, ctx: GuardContext) -> list[GuardIssue]:
    issues: list[GuardIssue] = []
    for cid in dict.fromkeys(cited_ids(text)):
        if cid not in ctx.evidence_ids and cid not in ctx.metric_ids:
            issues.append(GuardIssue(kind="unknown_citation", where=where, detail=cid))
        elif cid.startswith("M") and cid not in ctx.verified_metric_ids:
            issues.append(GuardIssue(kind="unverified_citation", where=where, detail=cid))
    for sentence in SENTENCE.split(text):
        figures = extract_figures(sentence)
        if not figures:
            continue
        if not cited_ids(sentence):
            issues.append(
                GuardIssue(
                    kind="uncited",
                    where=where,
                    detail=f"Figure(s) {', '.join(f.text for f in figures)} with no citation: "
                    f"{sentence.strip()[:160]}",
                )
            )
        for fig in figures:
            if not figure_is_grounded(fig, ctx.values):
                issues.append(
                    GuardIssue(
                        kind="ungrounded_number",
                        where=where,
                        detail=f"{fig.text} does not match any evidence or verified metric",
                    )
                )
    return issues
