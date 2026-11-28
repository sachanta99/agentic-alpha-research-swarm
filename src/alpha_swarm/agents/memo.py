"""Memo Synthesizer agent: writes the investment brief from verified data only.

A model drafts the memo if one is configured; the number guard then checks every section.
A rejected draft is sent back once with the exact issues; if it still fails, a deterministic
template memo is used, so a bad draft can never reach the reader.
"""

from __future__ import annotations

from ..fmt import fmt
from ..guard import GuardContext, check_text
from ..llm import LLM, SHARED_RULES, describe_error
from ..models import (
    AuditReport,
    DataBundle,
    GuardIssue,
    Memo,
    MemoDraft,
    MemoSection,
    QuantMetric,
    QuantReport,
    Stance,
)

DISCLAIMER = (
    "Generated automatically for research and demonstration. Not investment advice; "
    "verify against the cited filings before relying on any figure."
)


def _m(quant: QuantReport, name: str, ok: set[str]) -> QuantMetric | None:
    m = quant.by_name(name)
    return m if m is not None and m.id in ok and m.value is not None else None


def _c(m: QuantMetric) -> str:
    return f"{fmt(m.value, m.unit)} [{m.id}]"


def rule_stance(audit: AuditReport, quant: QuantReport, ok: set[str]) -> Stance:
    highs = sum(1 for f in audit.flags if f.severity == "high")
    mediums = sum(1 for f in audit.flags if f.severity == "medium" and f.category != "data_gap")
    growth = _m(quant, "revenue_growth_yoy", ok)
    margin = _m(quant, "operating_margin", ok)
    if highs >= 1 or mediums >= 4:
        return "cautious"
    if growth and margin and (growth.value or 0) > 0 and (margin.value or 0) > 0.1 and mediums <= 2:
        return "constructive"
    return "neutral"


def template_memo(bundle: DataBundle, quant: QuantReport, audit: AuditReport) -> MemoDraft:
    ok = audit.verified_ids
    name = bundle.company_name or bundle.ticker

    def g(name: str) -> QuantMetric | None:
        return _m(quant, name, ok)

    sections: list[MemoSection] = []

    stance = rule_stance(audit, quant, ok)
    reviews = audit.challenge.reviews
    supported = sum(1 for r in reviews if r.verdict == "supported")
    failed = sorted({v.metric_id for v in audit.verifications if not v.ok})
    highs = sum(1 for f in audit.flags if f.severity == "high")
    mediums = sum(1 for f in audit.flags if f.severity == "medium")
    summary = [
        f"{name} ({bundle.ticker}): research view **{stance}**.",
        "The auditor re-derived every metric from its cited inputs"
        + (
            f"; {', '.join(failed)} did not reproduce and are excluded."
            if failed
            else " and all reproduced."
        ),
        f"It raised {highs} high- and {mediums} medium-severity flags and found {supported} of "
        f"{len(reviews)} bull-thesis points fully supported.",
    ]
    sections.append(MemoSection(heading="Summary", body=" ".join(summary)))

    perf: list[str] = []
    years = bundle.fiscal_years("revenue")
    if years and (rev := bundle.by_key(f"revenue:FY{years[0]}")) and rev.value is not None:
        perf.append(f"Revenue for FY{years[0]} was {fmt(rev.value, rev.unit)} [{rev.id}].")
    if m := g("revenue_growth_yoy"):
        cagr = g("revenue_cagr_3y")
        perf.append(
            f"That is {_c(m)} year over year"
            + (f" and {_c(cagr)} a year over three years." if cagr else ".")
        )
    margins = [x for x in (g("operating_margin"), g("net_margin"), g("ocf_margin")) if x]
    if margins:
        perf.append("Margins: " + ", ".join(f"{x.label.lower()} {_c(x)}" for x in margins) + ".")
    if (cc := g("cash_conversion")) and (roe := g("roe")):
        perf.append(f"Cash conversion is {_c(cc)} and return on equity {_c(roe)}.")
    if le := g("liabilities_to_equity"):
        perf.append(f"Liabilities stand at {_c(le)} equity.")
    sections.append(
        MemoSection(
            heading="Financial performance", body=" ".join(perf) or "No verified fundamentals."
        )
    )

    val: list[str] = []
    if (mc := bundle.by_key("market:market_cap")) and mc.value is not None:
        val.append(f"Market capitalisation is {fmt(mc.value, mc.unit)} [{mc.id}].")
    multiples = [x for x in (g("pe_ratio"), g("price_to_sales")) if x]
    if multiples:
        val.append(
            "The shares trade at "
            + " and ".join(f"{_c(x)} {x.label.split(' (')[0]}" for x in multiples)
            + "."
        )
    if y := g("ocf_yield"):
        val.append(f"Operating cash flow yield is {_c(y)}.")
    if (
        (sp := g("earnings_yield_spread"))
        and (t10 := bundle.by_key("macro:DGS10"))
        and t10.value is not None
    ):
        val.append(
            f"Against a 10-year Treasury yield of {fmt(t10.value, t10.unit)} [{t10.id}], "
            f"the earnings yield spread is {_c(sp)}."
        )
    if (ff := bundle.by_key("macro:FEDFUNDS")) and ff.value is not None:
        val.append(f"The effective fed funds rate is {fmt(ff.value, ff.unit)} [{ff.id}].")
    sections.append(
        MemoSection(
            heading="Valuation and rates", body=" ".join(val) or "No verified valuation data."
        )
    )

    mkt = [x for x in (g("return_1y"), g("volatility_1y"), g("max_drawdown_1y")) if x]
    if mkt:
        body = (
            "Over the past year: "
            + "; ".join(f"{x.label.split(' (')[0].lower()} {_c(x)}" for x in mkt)
            + "."
        )
        if bundle.prices_synthetic:
            body += (
                " (Offline run: the price history is synthetic, so these three figures are "
                "illustrative only.)"
            )
        sections.append(MemoSection(heading="Market behaviour", body=body))

    bull = []
    for r in reviews:
        if r.point_index >= len(quant.thesis.points):
            continue
        if r.verdict == "unsupported":
            # The claim itself may contain the very figure the auditor rejected; do not repeat it.
            bull.append(
                f"- **Unsupported**: thesis point {r.point_index + 1} was rejected by the "
                "auditor because it relied on a figure or citation that could not be verified."
            )
        else:
            bull.append(
                f"- **{r.verdict.capitalize()}**: {quant.thesis.points[r.point_index].claim} "
                f"Auditor: {r.reason}"
            )
    sections.append(
        MemoSection(heading="Bull case, as reviewed by the auditor", body="\n".join(bull))
    )

    risk_lines = []
    for f in audit.flags:
        if f.category == "data_gap":
            continue
        if f.category == "verification":
            mid = f.finding.split(" ", 1)[0]
            risk_lines.append(
                f"- **{f.severity}** · verification: metric {mid} did not reproduce "
                "from its inputs and is excluded from this memo."
            )
        elif f.category == "thesis_unsupported":
            risk_lines.append(
                f"- **{f.severity}** · thesis: {f.finding.split(':', 1)[0]} stated a "
                "figure or citation the auditor could not verify."
            )
        else:
            risk_lines.append(f"- **{f.severity}** · {f.category.replace('_', ' ')}: {f.finding}")
    sections.append(
        MemoSection(
            heading="Risks and auditor findings", body="\n".join(risk_lines) or "No material flags."
        )
    )

    rationale = {
        "constructive": "Growth and margins are verified and the auditor raised no high-severity flags.",
        "neutral": "Verified fundamentals are mixed against the auditor's findings.",
        "cautious": "The auditor raised high-severity or several medium-severity concerns.",
    }[stance]
    return MemoDraft(
        title=f"{name} ({bundle.ticker}) research brief",
        stance=stance,
        stance_rationale=rationale,
        sections=sections,
    )


MEMO_SYSTEM = (
    "You are the Memo Synthesizer on an equity research team. Write an institutional-grade "
    "research brief from verified data, the reviewed bull thesis and the auditor's findings. "
    "Give real weight to the auditor's counterpoints. Use sections such as Summary, Financial "
    "performance, Valuation and rates, Market behaviour, Bull case vs. auditor, Risks, and Data "
    "gaps. Pick a stance (constructive, neutral or cautious) and justify it.\n\n" + SHARED_RULES
)


def facts_for_prompt(bundle: DataBundle, quant: QuantReport, ok: set[str]) -> str:
    lines = ["Verified metrics:"]
    lines += [
        f"[{m.id}] {m.label} ({m.period or 'n/a'}): {fmt(m.value, m.unit)}"
        for m in quant.metrics
        if m.id in ok and m.value is not None
    ]
    lines.append("\nEvidence:")
    for e in bundle.evidence:
        if e.kind == "filing":
            lines.append(f"[{e.id}] {e.label}")
        elif e.value is not None:
            lines.append(f"[{e.id}] {e.label}: {fmt(e.value, e.unit)} (as of {e.as_of})")
    return "\n".join(lines)


def llm_memo(
    llm: LLM, bundle: DataBundle, quant: QuantReport, audit: AuditReport, feedback: list[GuardIssue]
) -> MemoDraft:
    ok = audit.verified_ids
    reviews = "\n".join(
        f"- Point {r.point_index + 1} ({r.verdict}): {quant.thesis.points[r.point_index].claim} | {r.reason}"
        for r in audit.challenge.reviews
        if r.point_index < len(quant.thesis.points)
    )
    counter = "\n".join(f"- {c.claim}" for c in audit.challenge.counterpoints) or "- none"
    flags = (
        "\n".join(
            f"- [{f.severity}] {f.category}: {f.finding}"
            for f in audit.flags
            if f.category != "verification"
        )
        or "- none"
    )
    excluded = ", ".join(audit.unverified) or "none"
    prompt = (
        f"Company: {bundle.company_name or bundle.ticker} ({bundle.ticker})\n\n"
        f"{facts_for_prompt(bundle, quant, ok)}\n\n"
        f"Bull thesis points with the auditor's verdicts:\n{reviews}\n\n"
        f"Auditor counterpoints:\n{counter}\n\nRisk flags:\n{flags}\n\n"
        f"Metrics excluded for failing verification (do not cite): {excluded}\n"
        f"Data gaps: {'; '.join(bundle.gaps) or 'none'}\n"
        + (
            "Prices are SYNTHETIC in this run; say market metrics are illustrative.\n"
            if bundle.prices_synthetic
            else ""
        )
    )
    if feedback:
        prompt += (
            "\nYour previous draft was rejected by the number guard. Fix exactly these:\n"
            + "\n".join(f"- {i.where}: {i.kind}: {i.detail}" for i in feedback)
        )
    return llm.structured(MEMO_SYSTEM, prompt, MemoDraft)


def guard_draft(draft: MemoDraft, ctx: GuardContext) -> list[GuardIssue]:
    issues = check_text(draft.stance_rationale, "stance rationale", ctx)
    for s in draft.sections:
        issues += check_text(s.body, s.heading, ctx)
    return issues


def write_memo(bundle: DataBundle, quant: QuantReport, audit: AuditReport, llm: LLM | None) -> Memo:
    ctx = GuardContext.build(bundle, quant, verified=audit.verified_ids)
    caught: list[GuardIssue] = []
    errors: list[str] = []
    attempts = 0
    if llm is not None:
        feedback: list[GuardIssue] = []
        for _ in range(2):
            attempts += 1
            try:
                draft = llm_memo(llm, bundle, quant, audit, feedback)
            except Exception as exc:
                errors.append(f"memo: {describe_error(exc)}")
                break
            issues = guard_draft(draft, ctx)
            if not issues:
                memo = Memo(
                    draft=draft,
                    author=llm.name,
                    attempts=attempts,
                    guard_issues_fixed=caught,
                    llm_errors=errors,
                )
                memo.markdown = render_markdown(memo, bundle, quant, audit)
                return memo
            caught += issues
            feedback = issues
    draft = template_memo(bundle, quant, audit)
    leftover = guard_draft(draft, ctx)
    if leftover:  # the template must always pass; fail loudly in tests if it does not
        raise AssertionError(f"Template memo failed the number guard: {leftover}")
    memo = Memo(
        draft=draft,
        author="template",
        attempts=attempts + 1,
        guard_issues_fixed=caught,
        llm_errors=errors,
    )
    memo.markdown = render_markdown(memo, bundle, quant, audit)
    return memo


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(memo: Memo, bundle: DataBundle, quant: QuantReport, audit: AuditReport) -> str:
    d = memo.draft
    ok = audit.verified_ids
    out = [
        f"# {d.title}",
        "",
        f"**Research view: {d.stance}.** {d.stance_rationale}",
        "",
        f"> {DISCLAIMER}",
        "",
    ]
    for s in d.sections:
        out += [f"## {s.heading}", "", s.body, ""]

    # Raw upstream error text is shown as-is here, outside the guarded prose.
    gaps = [f"- {gap}" for gap in bundle.gaps] + [
        f"- Metric {mid} failed verification on every pass and was excluded."
        for mid in audit.unverified
    ]
    out += ["## Data gaps and limitations", "", "\n".join(gaps) or "- None found.", ""]

    out += [
        "## Metrics (computed in Python, verified by the auditor)",
        "",
        "| Id | Metric | Value | Formula | Inputs | Verified |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    vmap = {v.metric_id: v for v in audit.verifications}
    for m in quant.metrics:
        v = vmap.get(m.id)
        status = (
            "yes"
            if m.id in ok and m.value is not None
            else ("n/a" if m.value is None else "**no**")
        )
        if v and v.method == "independent" and v.ok:
            status = "yes (recomputed independently)"
        out.append(
            f"| {m.id} | {_md_cell(m.label)} | {fmt(m.value, m.unit) if m.id in ok else 'excluded'} | "
            f"{_md_cell(m.formula)} | {', '.join(m.inputs) or '—'} | {status} |"
        )

    out += ["", "## Evidence", "", "| Id | Item | Value | Source |", "| --- | --- | --- | --- |"]
    for e in bundle.evidence:
        src = f"[{_md_cell(e.source)}]({e.url})" if e.url else _md_cell(e.source)
        out.append(
            f"| {e.id} | {_md_cell(e.label)} | {fmt(e.value, e.unit) if e.value is not None else '—'} | {src} |"
        )

    out += [
        "",
        "## How this memo was produced",
        "",
        f"- Data Ingestion: {sum(c.ok for c in bundle.calls)} of {len(bundle.calls)} upstream calls "
        "succeeded (SEC EDGAR and FRED via fin-edgar-mcp-server; prices via "
        + ("synthetic offline data" if bundle.prices_synthetic else "Yahoo Finance")
        + ").",
        f"- Quant Analyst: {len(quant.metrics)} metrics computed in Python "
        f"(pass {quant.pass_number}); bull thesis by {quant.thesis_author}.",
        f"- Risk Auditor: {len(ok)} metrics verified, {len(audit.flags)} flags; "
        f"challenge by {audit.challenge_author}.",
        f"- Memo Synthesizer: written by {memo.author} in {memo.attempts} attempt(s); "
        f"the number guard rejected {len(memo.guard_issues_fixed)} issue(s) in earlier drafts.",
    ]
    model_errors = quant.llm_errors + audit.llm_errors + memo.llm_errors
    if model_errors:
        out.append("- Model calls that failed or were rejected (deterministic fallbacks used):")
        out += [f"  - {_md_cell(e)}" for e in model_errors]
    out.append("")
    return "\n".join(out)
