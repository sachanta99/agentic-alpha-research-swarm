"""Risk & Compliance Auditor agent: an adversarial check on the Quant Analyst.

1. Re-derives every metric from its cited evidence (formula metrics by re-evaluating the
   expression, price metrics by an independent recomputation) and checks fiscal periods line up.
   Metrics that fail go back to the quant agent; after the last pass they are barred from the memo.
2. Applies deterministic risk rules (leverage, earnings quality, valuation, volatility, staleness,
   data gaps, restatements, notable 8-K items).
3. Challenges the bull thesis: every figure must be grounded and cited, then each point is
   judged supported, overstated or unsupported (by a model if available, else by rules).
"""

from __future__ import annotations

import math
from datetime import date

from ..fmt import eval_expr, expr_names, fmt
from ..guard import GuardContext, check_text
from ..llm import LLM, SHARED_RULES, describe_error
from ..models import (
    AuditReport,
    Counterpoint,
    DataBundle,
    PointReview,
    QuantMetric,
    QuantReport,
    RiskFlag,
    ThesisChallenge,
    Verification,
)
from .quant import metrics_table, series_stats

MAX_QUANT_PASSES = 2
REL_TOL = 1e-9
GROWTH_GAPS = {"revenue_growth_yoy": 1, "revenue_cagr_3y": 3}
NOTABLE_8K = {
    "1.03": "bankruptcy or receivership",
    "2.06": "material impairment",
    "4.01": "change of auditor",
    "4.02": "non-reliance on previously issued financial statements",
    "5.02": "departure or appointment of directors or officers",
    "3.01": "delisting notice",
}


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12)


def verify_metric(m: QuantMetric, bundle: DataBundle) -> Verification:
    def fail(reason: str, recomputed: float | None = None, method: str = "expr") -> Verification:
        return Verification(
            metric_id=m.id,
            ok=False,
            reported=m.value,
            recomputed=recomputed,
            method=method,  # type: ignore[arg-type]
            reason=reason,
        )

    if m.value is None:
        return Verification(
            metric_id=m.id,
            ok=True,
            reported=None,
            recomputed=None,
            method="skipped",
            reason=m.note or "No value reported",
        )
    if m.expr is None:
        if bundle.prices_evidence_id not in m.inputs or len(bundle.prices) <= 30:
            return fail("Price metric does not cite the price history", method="independent")
        recomputed = series_stats([p.close for p in bundle.prices]).get(m.name)
        if recomputed is None:
            return fail("No independent method for this metric", method="independent")
        if not _close(recomputed, m.value):
            return fail("Independent recomputation disagrees", recomputed, "independent")
        return Verification(
            metric_id=m.id, ok=True, reported=m.value, recomputed=recomputed, method="independent"
        )

    names = expr_names(m.expr)
    if set(names) != set(m.inputs):
        return fail(f"Expression uses {names} but cites {m.inputs}")
    values: dict[str, float] = {}
    for eid in names:
        ev = bundle.by_id(eid)
        if ev is None or ev.value is None:
            return fail(f"Cited evidence {eid} is missing or has no value")
        values[eid] = ev.value
    try:
        recomputed = eval_expr(m.expr, values)
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        return fail(f"Expression could not be evaluated: {exc}")
    if not _close(recomputed, m.value):
        return fail("Reported value does not match its formula and inputs", recomputed)

    years = sorted(
        {
            int(ev.detail["fiscal_year"])
            for eid in names
            if (ev := bundle.by_id(eid)) and ev.kind == "xbrl_fact"
        }
    )
    gap = GROWTH_GAPS.get(m.name)
    if gap is not None:
        if len(years) != 2 or years[1] - years[0] != gap:
            return fail(
                f"Growth inputs span fiscal years {years}; expected a {gap}-year gap", recomputed
            )
    elif len(years) > 1:
        return fail(f"Ratio mixes fiscal years {years}", recomputed)
    return Verification(
        metric_id=m.id, ok=True, reported=m.value, recomputed=recomputed, method="expr"
    )


def risk_flags(
    bundle: DataBundle, quant: QuantReport, ok_ids: set[str], as_of: date
) -> list[RiskFlag]:
    flags: list[RiskFlag] = []
    by = {m.name: m for m in quant.metrics if m.id in ok_ids and m.value is not None}

    def flag(sev: str, cat: str, finding: str, *cites: str) -> None:
        flags.append(RiskFlag(severity=sev, category=cat, finding=finding, citations=list(cites)))  # type: ignore[arg-type]

    def rule(name: str, test: bool, sev: str, cat: str, text: str) -> None:
        m = by.get(name)
        if m is not None and test:
            flag(sev, cat, text.format(v=f"{fmt(m.value, m.unit)} [{m.id}]"), m.id)

    v = {k: m.value for k, m in by.items()}
    rule(
        "liabilities_to_equity",
        (v.get("liabilities_to_equity") or 0) > 3,
        "medium",
        "leverage",
        "Liabilities are {v} of equity; a thin equity base (often from buybacks) magnifies ROE and risk.",
    )
    rule(
        "cash_conversion",
        (v.get("cash_conversion") or 1) < 0.8,
        "high",
        "earnings_quality",
        "Cash conversion is only {v}: reported profit is not turning into operating cash.",
    )
    rule(
        "revenue_growth_yoy",
        (v.get("revenue_growth_yoy") or 0) < 0,
        "medium",
        "growth",
        "Revenue fell year over year ({v}).",
    )
    rule(
        "pe_ratio",
        (v.get("pe_ratio") or 0) > 35,
        "medium",
        "valuation",
        "P/E of {v} prices in sustained growth; little margin of safety.",
    )
    years = bundle.fiscal_years("revenue")
    ni = bundle.by_key(f"net_income:FY{years[0]}") if years else None
    if ni is not None and ni.value is not None and ni.value <= 0:
        flag(
            "high",
            "profitability",
            f"Net loss of {fmt(-ni.value, ni.unit)} [{ni.id}] in FY{years[0]}; P/E and cash "
            "conversion are not meaningful.",
            ni.id,
        )
    rule(
        "earnings_yield_spread",
        (v.get("earnings_yield_spread") or 0) < 0,
        "medium",
        "valuation",
        "Earnings yield is below the 10-year Treasury yield (spread {v}).",
    )
    rule(
        "volatility_1y",
        (v.get("volatility_1y") or 0) > 0.40,
        "medium",
        "market_risk",
        "Annualised volatility of {v} is high.",
    )
    if (dd := by.get("max_drawdown_1y")) and dd.value is not None and dd.value < -0.30:
        flag(
            "medium",
            "market_risk",
            f"The shares fell {fmt(-dd.value, 'pct')} [{dd.id}] peak to trough over the past year.",
            dd.id,
        )
    rule(
        "ocf_margin",
        (v.get("ocf_margin") or 0) < 0,
        "high",
        "liquidity",
        "Operating cash flow is negative ({v}).",
    )

    # Staleness of fundamentals and prices.
    rev_years = bundle.fiscal_years("revenue")
    if rev_years:
        ev = bundle.by_key(f"revenue:FY{rev_years[0]}")
        if ev and ev.as_of and (as_of - ev.as_of).days > 456:
            flag(
                "medium",
                "staleness",
                f"Latest annual figures are for the period ending {ev.as_of} [{ev.id}], "
                "more than 15 months ago.",
                ev.id,
            )
    price = bundle.by_key("market:price")
    if price and price.as_of and (as_of - price.as_of).days > 7:
        flag("low", "staleness", f"Share price is from {price.as_of} [{price.id}].", price.id)
    if bundle.prices_synthetic and bundle.prices_evidence_id:
        flag(
            "info",
            "synthetic_data",
            f"Offline run: the 1-year price history [{bundle.prices_evidence_id}] is synthetic, "
            "so return, volatility and drawdown are illustrative only.",
            bundle.prices_evidence_id,
        )

    for e in bundle.evidence:
        if e.kind == "xbrl_fact" and e.detail.get("restated"):
            flag(
                "low",
                "restatement",
                f"{e.label} was later restated; the latest filed value is used [{e.id}].",
                e.id,
            )
        if e.kind == "filing" and e.detail.get("form") == "8-K":
            desc = str(e.detail.get("description") or "")
            for item, meaning in NOTABLE_8K.items():
                if item in desc:
                    flag(
                        "high" if item in ("1.03", "4.02", "3.01") else "medium",
                        "filing_event",
                        f"8-K filed {e.as_of} reports Item {item} ({meaning}) [{e.id}].",
                        e.id,
                    )

    for gap in bundle.gaps:
        flag("medium" if "failed" in gap or "unavailable" in gap else "low", "data_gap", gap)
    return flags


def template_challenge(
    quant: QuantReport, flags: list[RiskFlag], failed: set[str], point_issues: dict[int, list[str]]
) -> ThesisChallenge:
    reviews = []
    for i, p in enumerate(quant.thesis.points):
        bad = [c for c in p.citations if c in failed]
        if point_issues.get(i):
            reviews.append(
                PointReview(
                    point_index=i, verdict="unsupported", reason="; ".join(point_issues[i])[:400]
                )
            )
        elif bad:
            reviews.append(
                PointReview(
                    point_index=i,
                    verdict="unsupported",
                    reason=f"Relies on metric(s) that failed verification: {', '.join(bad)}.",
                )
            )
        elif not p.citations:
            reviews.append(
                PointReview(point_index=i, verdict="unsupported", reason="No citations.")
            )
        else:
            cats = {f.category for f in flags if set(f.citations) & set(p.citations)}
            if cats:
                reviews.append(
                    PointReview(
                        point_index=i,
                        verdict="overstated",
                        citations=p.citations,
                        reason=f"Figures check out, but the auditor raised {', '.join(sorted(cats))} "
                        f"concerns on the same metric(s) [{', '.join(p.citations)}].",
                    )
                )
            else:
                reviews.append(
                    PointReview(
                        point_index=i,
                        verdict="supported",
                        citations=p.citations,
                        reason=f"Figures match verified metrics [{', '.join(p.citations)}].",
                    )
                )
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    counter = [
        Counterpoint(claim=f.finding, citations=f.citations)
        for f in sorted(flags, key=lambda f: order[f.severity])
        if f.severity in ("high", "medium") and f.category != "data_gap"
    ][:6]
    return ThesisChallenge(reviews=reviews, counterpoints=counter)


CHALLENGE_SYSTEM = (
    "You are the Risk & Compliance Auditor on an equity research team. Your job is to challenge "
    "the Quant Analyst's bull thesis: judge each point as supported, overstated or unsupported, "
    "and raise the strongest counterpoints. Be specific and skeptical, but fair.\n\n" + SHARED_RULES
)


def llm_challenge(
    llm: LLM, bundle: DataBundle, quant: QuantReport, flags: list[RiskFlag], failed: set[str]
) -> ThesisChallenge:
    points = "\n".join(
        f"{i}. {p.claim} (cites {', '.join(p.citations) or 'nothing'})"
        for i, p in enumerate(quant.thesis.points)
    )
    flag_text = "\n".join(f"- [{f.severity}] {f.category}: {f.finding}" for f in flags) or "- none"
    verified = [m for m in quant.metrics if m.id not in failed]
    prompt = (
        f"Company: {bundle.company_name or bundle.ticker}\n\n"
        f"Verified metrics:\n{metrics_table(verified)}\n\n"
        f"Metrics that FAILED verification (treat claims using them as unsupported): "
        f"{', '.join(sorted(failed)) or 'none'}\n\n"
        f"Rule-based risk flags:\n{flag_text}\n\n"
        f"Bull thesis summary: {quant.thesis.summary}\nPoints:\n{points}\n\n"
        "Review every point (point_index is 0-based) and give up to 5 counterpoints."
    )
    return llm.structured(CHALLENGE_SYSTEM, prompt, ThesisChallenge)


def run_audit(bundle: DataBundle, quant: QuantReport, llm: LLM | None, as_of: date) -> AuditReport:
    verifications = [verify_metric(m, bundle) for m in quant.metrics]
    failed = {v.metric_id for v in verifications if not v.ok}
    ok_ids = {v.metric_id for v in verifications if v.ok}
    flags = [
        RiskFlag(
            severity="high",
            category="verification",
            finding=f"{v.metric_id} failed verification: {v.reason} "
            f"(reported {v.reported}, recomputed {v.recomputed}).",
            citations=[],
        )
        for v in verifications
        if not v.ok
    ]
    flags += risk_flags(bundle, quant, ok_ids, as_of)

    ctx = GuardContext.build(bundle, quant, verified=ok_ids)
    point_issues: dict[int, list[str]] = {}
    for i, p in enumerate(quant.thesis.points):
        issues = check_text(p.claim, f"thesis point {i}", ctx)
        if issues:
            point_issues[i] = [f"{x.kind}: {x.detail}" for x in issues]
            flags.append(
                RiskFlag(
                    severity="medium",
                    category="thesis_unsupported",
                    finding=f"Bull thesis point {i + 1}: {point_issues[i][0]}",
                )
            )
    for x in check_text(quant.thesis.summary, "thesis summary", ctx):
        flags.append(
            RiskFlag(
                severity="medium",
                category="thesis_unsupported",
                finding=f"Bull thesis summary: {x.kind}: {x.detail}",
            )
        )

    challenge, author = None, "template"
    errors: list[str] = []
    if llm is not None:
        try:
            candidate = llm_challenge(llm, bundle, quant, flags, failed)
            texts = [r.reason for r in candidate.reviews] + [
                c.claim for c in candidate.counterpoints
            ]
            issues = [i for t in texts for i in check_text(t, "challenge", ctx)]
            if issues:
                errors.append(f"challenge rejected by the number guard: {issues[0].detail}")
            elif len(candidate.reviews) != len(quant.thesis.points):
                errors.append("challenge rejected: it did not review every thesis point")
            else:
                challenge, author = candidate, llm.name
        except Exception as exc:
            errors.append(f"challenge: {describe_error(exc)}")
            challenge = None
    if challenge is None:
        challenge = template_challenge(quant, flags, failed, point_issues)

    last_pass = quant.pass_number >= MAX_QUANT_PASSES
    return AuditReport(
        verifications=verifications,
        flags=flags,
        challenge=challenge,
        challenge_author=author,
        llm_errors=errors,
        send_back=[] if last_pass else sorted(failed),
        unverified=sorted(failed) if last_pass else [],
    )
