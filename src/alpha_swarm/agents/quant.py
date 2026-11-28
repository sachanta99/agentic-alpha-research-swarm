"""Quant Analyst agent: computes every metric in Python, then (optionally) has a model write the
bull thesis from those metrics. The model never produces a number; it can only cite ids.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

from ..fmt import eval_expr, fmt
from ..llm import LLM, SHARED_RULES, describe_error
from ..models import BullThesis, DataBundle, Evidence, QuantMetric, QuantReport, ThesisPoint

TRADING_DAYS = 252
SERIES_METRICS = ("return_1y", "volatility_1y", "max_drawdown_1y")

QuantHook = Callable[[list[QuantMetric], int], list[QuantMetric]]


class _Calc:
    def __init__(self, bundle: DataBundle) -> None:
        self.b = bundle
        self.metrics: list[QuantMetric] = []
        years = bundle.fiscal_years("revenue")
        self.fy = years[0] if years else None

    def fact(self, metric: str, fy: int | None) -> Evidence | None:
        return self.b.by_key(f"{metric}:FY{fy}") if fy is not None else None

    def add(
        self,
        name: str,
        label: str,
        unit: str,
        formula: str,
        expr: str | None,
        inputs: list[Evidence | None],
        period: str | None,
        value: float | None = None,
        note: str | None = None,
    ) -> None:
        present = [e for e in inputs if e is not None and (e.value is not None or expr is None)]
        if expr is not None and len(present) == len(inputs):
            names = {e.id: float(e.value) for e in present if e.value is not None}
            try:
                value = eval_expr(expr.format(*[e.id for e in present]), names)
                if not math.isfinite(value):
                    value, note = None, "Not finite (division by zero?)"
            except ZeroDivisionError:
                value, note = None, "Division by zero"
            expr = expr.format(*[e.id for e in present])
        elif expr is not None:
            missing = sum(1 for e in inputs if e is None or e.value is None)
            value, expr, note = None, None, f"{missing} input(s) missing"
        self.metrics.append(
            QuantMetric(
                id=f"M{len(self.metrics) + 1}",
                name=name,
                label=label,
                value=value,
                unit=unit,  # type: ignore[arg-type]
                formula=formula,
                expr=expr,
                inputs=[e.id for e in inputs if e is not None],
                period=period,
                note=note,
            )
        )


def series_stats(closes: list[float]) -> dict[str, float]:
    """1y return, annualised volatility of daily log returns, and max drawdown."""
    rets = [math.log(b / a) for a, b in itertools.pairwise(closes)]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    peak, mdd = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        mdd = min(mdd, c / peak - 1)
    return {
        "return_1y": closes[-1] / closes[0] - 1,
        "volatility_1y": math.sqrt(var) * math.sqrt(TRADING_DAYS),
        "max_drawdown_1y": mdd,
    }


def compute_metrics(bundle: DataBundle) -> list[QuantMetric]:
    c = _Calc(bundle)
    fy = c.fy
    p = f"FY{fy}" if fy else None
    rev, rev1, rev3 = (
        c.fact("revenue", fy),
        c.fact("revenue", fy and fy - 1),
        c.fact("revenue", fy and fy - 3),
    )
    ni, opi, ocf = (
        c.fact("net_income", fy),
        c.fact("operating_income", fy),
        c.fact("operating_cash_flow", fy),
    )
    eq, liab, assets = (
        c.fact("stockholders_equity", fy),
        c.fact("total_liabilities", fy),
        c.fact("total_assets", fy),
    )
    eps = c.fact("eps_diluted", fy)
    price, mcap = bundle.by_key("market:price"), bundle.by_key("market:market_cap")
    dgs10 = bundle.by_key("macro:DGS10")

    c.add(
        "revenue_growth_yoy",
        "Revenue growth (YoY)",
        "pct",
        "revenue / prior-year revenue - 1",
        "{0} / {1} - 1",
        [rev, rev1],
        p,
    )
    c.add(
        "revenue_cagr_3y",
        "Revenue CAGR (3y)",
        "pct",
        "(revenue / revenue 3y earlier)^(1/3) - 1",
        "({0} / {1}) ** (1 / 3) - 1",
        [rev, rev3],
        f"FY{fy - 3}-FY{fy}" if fy else None,
    )
    c.add(
        "operating_margin",
        "Operating margin",
        "pct",
        "operating income / revenue",
        "{0} / {1}",
        [opi, rev],
        p,
    )
    c.add("net_margin", "Net margin", "pct", "net income / revenue", "{0} / {1}", [ni, rev], p)
    c.add(
        "ocf_margin",
        "Operating cash flow margin",
        "pct",
        "operating cash flow / revenue",
        "{0} / {1}",
        [ocf, rev],
        p,
    )
    loss = ni is not None and ni.value is not None and ni.value <= 0
    if loss:
        c.add(
            "cash_conversion",
            "Cash conversion",
            "x",
            "operating cash flow / net income",
            None,
            [ocf, ni],
            p,
            note="Not meaningful: net income is zero or negative",
        )
    else:
        c.add(
            "cash_conversion",
            "Cash conversion",
            "x",
            "operating cash flow / net income",
            "{0} / {1}",
            [ocf, ni],
            p,
        )
    c.add(
        "roe",
        "Return on equity",
        "pct",
        "net income / year-end stockholders' equity",
        "{0} / {1}",
        [ni, eq],
        p,
    )
    c.add(
        "liabilities_to_equity",
        "Liabilities to equity",
        "x",
        "total liabilities / stockholders' equity",
        "{0} / {1}",
        [liab, eq],
        p,
    )
    c.add(
        "liabilities_to_assets",
        "Liabilities to assets",
        "pct",
        "total liabilities / total assets",
        "{0} / {1}",
        [liab, assets],
        p,
    )
    if eps is not None and eps.value is not None and eps.value <= 0:
        c.add(
            "pe_ratio",
            "P/E (trailing fiscal-year EPS)",
            "x",
            "share price / diluted EPS",
            None,
            [price, eps],
            p,
            note="Not meaningful: diluted EPS is zero or negative",
        )
    else:
        c.add(
            "pe_ratio",
            "P/E (trailing fiscal-year EPS)",
            "x",
            "share price / diluted EPS",
            "{0} / {1}",
            [price, eps],
            p,
        )
    c.add(
        "price_to_sales",
        "Price to sales",
        "x",
        "market capitalisation / revenue",
        "{0} / {1}",
        [mcap, rev],
        p,
    )
    c.add(
        "ocf_yield",
        "Operating cash flow yield",
        "pct",
        "operating cash flow / market cap",
        "{0} / {1}",
        [ocf, mcap],
        p,
    )
    c.add(
        "earnings_yield_spread",
        "Earnings yield minus 10y Treasury",
        "pct",
        "diluted EPS / share price - 10y Treasury yield / 100",
        "{0} / {1} - {2} / 100",
        [eps, price, dgs10],
        p,
    )

    pe = bundle.by_id(bundle.prices_evidence_id) if bundle.prices_evidence_id else None
    stats = series_stats([pt.close for pt in bundle.prices]) if len(bundle.prices) > 30 else {}
    labels = {
        "return_1y": ("Share price return (1y)", "last close / first close - 1"),
        "volatility_1y": ("Volatility (1y, annualised)", "stdev of daily log returns × √252"),
        "max_drawdown_1y": ("Max drawdown (1y)", "largest peak-to-trough fall in daily closes"),
    }
    for name in SERIES_METRICS:
        label, formula = labels[name]
        c.add(
            name,
            label,
            "pct",
            formula,
            None,
            [pe] if pe else [],
            "trailing 1y",
            value=stats.get(name),
            note=None if stats else "No price history",
        )
    return c.metrics


# ---------- thesis ----------


def _cite(m: QuantMetric) -> str:
    return f"{fmt(m.value, m.unit)} [{m.id}]"


def template_thesis(bundle: DataBundle, metrics: list[QuantMetric]) -> BullThesis:
    by = {m.name: m for m in metrics if m.value is not None}
    pts: list[ThesisPoint] = []

    def point(claim: str, *ms: QuantMetric) -> None:
        pts.append(ThesisPoint(claim=claim, citations=[m.id for m in ms]))

    if (g := by.get("revenue_growth_yoy")) and g.value is not None and g.value > 0:
        cagr = by.get("revenue_cagr_3y")
        extra = f", against a 3-year CAGR of {_cite(cagr)}" if cagr else ""
        point(f"Revenue grew {_cite(g)} year over year{extra}.", g, *([cagr] if cagr else []))
    if (om := by.get("operating_margin")) and om.value is not None and om.value > 0.15:
        point(f"Operating margin of {_cite(om)} shows strong pricing power.", om)
    if (cc := by.get("cash_conversion")) and cc.value is not None and cc.value >= 1:
        point(f"Earnings are backed by cash: cash conversion is {_cite(cc)}.", cc)
    if (roe := by.get("roe")) and roe.value is not None and roe.value > 0.15:
        point(f"Return on equity of {_cite(roe)} indicates efficient use of capital.", roe)
    if (y := by.get("ocf_yield")) and y.value is not None and y.value > 0:
        point(
            f"The business generates an operating cash flow yield of {_cite(y)} at today's price.",
            y,
        )
    if not pts:
        any_m = next(iter(by.values()), None)
        if any_m is None:
            return BullThesis(
                summary="Not enough verified data to form a bull case.",
                points=[ThesisPoint(claim="No metrics could be computed.", citations=[])],
            )
        point(f"{any_m.label} stands at {_cite(any_m)}.", any_m)
    name = bundle.company_name or bundle.ticker
    return BullThesis(
        summary=f"{name} combines growth, profitability and cash generation "
        f"({', '.join('[' + m + ']' for p in pts for m in p.citations[:1])}).",
        points=pts[:6],
    )


THESIS_SYSTEM = (
    "You are the Quant Analyst on an equity research team. Write the strongest honest bull "
    "case for the company using only the computed metrics you are given. A separate Risk "
    "Auditor will check every figure and citation, so do not overreach.\n\n" + SHARED_RULES
)


def metrics_table(metrics: list[QuantMetric]) -> str:
    rows = [
        f"[{m.id}] {m.label} ({m.period or 'n/a'}): {fmt(m.value, m.unit)}"
        + (f" — {m.note}" if m.note else "")
        for m in metrics
    ]
    return "\n".join(rows)


def llm_thesis(llm: LLM, bundle: DataBundle, metrics: list[QuantMetric]) -> BullThesis:
    prompt = (
        f"Company: {bundle.company_name or bundle.ticker} ({bundle.ticker})\n\n"
        f"Computed metrics:\n{metrics_table(metrics)}\n\n"
        "Write a bull thesis: a one-sentence summary and 3 to 5 points. Each point's citations "
        "list must contain the ids it cites inline."
    )
    return llm.structured(THESIS_SYSTEM, prompt, BullThesis)


def run_quant(
    bundle: DataBundle, llm: LLM | None, pass_number: int, hook: QuantHook | None = None
) -> QuantReport:
    metrics = compute_metrics(bundle)
    if hook is not None:
        metrics = hook(metrics, pass_number)
    author = "template"
    thesis = None
    errors: list[str] = []
    if llm is not None:
        try:
            thesis = llm_thesis(llm, bundle, metrics)
            author = llm.name
        except Exception as exc:  # model or network failure: fall back, the auditor still runs
            errors.append(f"thesis: {describe_error(exc)}")
            thesis = None
    if thesis is None:
        thesis = template_thesis(bundle, metrics)
    return QuantReport(
        metrics=metrics,
        thesis=thesis,
        pass_number=pass_number,
        thesis_author=author,
        llm_errors=errors,
    )
