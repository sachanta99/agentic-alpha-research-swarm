import math

import pytest

from alpha_swarm.agents.auditor import run_audit, verify_metric
from alpha_swarm.agents.ingestion import ingest
from alpha_swarm.agents.quant import compute_metrics, run_quant, series_stats
from alpha_swarm.models import Evidence
from alpha_swarm.sources import FixtureTools, RecordedMarket, SourceError

from .conftest import as_of


def val(bundle, key):
    return bundle.by_key(key).value


# ---------- ingestion ----------


async def test_ingestion_builds_cited_evidence(aapl):
    assert aapl.company_name == "Apple Inc." and aapl.cik == "0000320193"
    ids = [e.id for e in aapl.evidence]
    assert ids == [f"E{i}" for i in range(1, len(ids) + 1)]
    rev = aapl.by_key("revenue:FY2026")
    assert rev.value == 478_834_000_000 and rev.url.startswith("https://www.sec.gov/Archives/")
    assert rev.detail["accession_number"] == "0000320193-26-000026"
    assert aapl.by_key("macro:DGS10").unit == "Percent"
    assert any(e.kind == "filing" for e in aapl.evidence)
    assert aapl.prices_synthetic and len(aapl.prices) > 200
    assert all(c.ok for c in aapl.calls) and aapl.gaps == []


async def test_ingestion_records_failures_as_gaps():
    fx = FixtureTools.for_ticker("AAPL")
    key = next(k for k in fx._calls if k.startswith("get_macro_indicator") and "10y" in k)
    fx._calls[key] = {"error": "[upstream_error] FRED timed out"}

    class BrokenMarket(RecordedMarket):
        def history(self, ticker, days=365):
            raise SourceError("no prices today")

    b = await ingest("AAPL", fx, BrokenMarket(fx.meta["quote"]), as_of())
    assert b.by_key("macro:DGS10") is None
    assert any("FRED timed out" in g for g in b.gaps)
    assert any("no prices today" in g for g in b.gaps)
    assert [c.ok for c in b.calls].count(False) == 2


# ---------- quant ----------


async def test_quant_metrics_match_hand_calculation(aapl):
    ms = {m.name: m for m in compute_metrics(aapl)}
    assert ms["revenue_growth_yoy"].value == pytest.approx(
        val(aapl, "revenue:FY2026") / val(aapl, "revenue:FY2025") - 1
    )
    assert ms["revenue_cagr_3y"].value == pytest.approx(
        (val(aapl, "revenue:FY2026") / val(aapl, "revenue:FY2023")) ** (1 / 3) - 1
    )
    assert ms["pe_ratio"].value == pytest.approx(
        val(aapl, "market:price") / val(aapl, "eps_diluted:FY2026")
    )
    assert ms["earnings_yield_spread"].value == pytest.approx(
        val(aapl, "eps_diluted:FY2026") / val(aapl, "market:price") - val(aapl, "macro:DGS10") / 100
    )
    for m in ms.values():
        assert m.id.startswith("M") and m.formula
        if m.expr:
            assert set(m.inputs) <= {e.id for e in aapl.evidence}


async def test_quant_marks_loss_ratios_not_meaningful(intc):
    ms = {m.name: m for m in compute_metrics(intc)}
    assert ms["pe_ratio"].value is None and "Not meaningful" in ms["pe_ratio"].note
    assert ms["cash_conversion"].value is None


def test_series_stats_known_values():
    s = series_stats([100.0, 110.0, 99.0, 121.0])
    assert s["return_1y"] == pytest.approx(0.21)
    assert s["max_drawdown_1y"] == pytest.approx(99 / 110 - 1)
    rets = [math.log(110 / 100), math.log(99 / 110), math.log(121 / 99)]
    mean = sum(rets) / 3
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / 2)
    assert s["volatility_1y"] == pytest.approx(sd * math.sqrt(252))


async def test_missing_inputs_give_none_not_guesses(aapl):
    aapl.evidence = [e for e in aapl.evidence if not e.key.startswith("operating_income")]
    m = next(m for m in compute_metrics(aapl) if m.name == "operating_margin")
    assert m.value is None and m.expr is None and "missing" in m.note


# ---------- auditor ----------


async def test_clean_run_verifies_everything(aapl):
    quant = run_quant(aapl, None, 1)
    audit = run_audit(aapl, quant, None, as_of())
    assert all(v.ok for v in audit.verifications)
    assert audit.send_back == [] and audit.unverified == []
    assert {v.method for v in audit.verifications} >= {"expr", "independent"}


def _tamper(name, factor=1.1, passes=(1,)):
    def hook(metrics, pass_number):
        if pass_number in passes:
            for m in metrics:
                if m.name == name:
                    m.value = m.value * factor
        return metrics

    return hook


async def test_tampered_metric_is_sent_back(aapl):
    quant = run_quant(aapl, None, 1, _tamper("operating_margin"))
    audit = run_audit(aapl, quant, None, as_of())
    bad = quant.by_name("operating_margin").id
    assert audit.send_back == [bad]
    v = next(v for v in audit.verifications if v.metric_id == bad)
    assert not v.ok and v.recomputed == pytest.approx(v.reported / 1.1)
    assert any(f.category == "verification" for f in audit.flags)


async def test_last_pass_bars_metric_instead_of_looping(aapl):
    quant = run_quant(aapl, None, 2, _tamper("roe", passes=(1, 2)))
    audit = run_audit(aapl, quant, None, as_of())
    assert audit.send_back == [] and audit.unverified == [quant.by_name("roe").id]


async def test_tampered_price_metric_caught_by_independent_recompute(aapl):
    quant = run_quant(aapl, None, 1, _tamper("volatility_1y", 0.5))
    audit = run_audit(aapl, quant, None, as_of())
    v = next(v for v in audit.verifications if v.metric_id == quant.by_name("volatility_1y").id)
    assert not v.ok and v.method == "independent"


async def test_period_mismatch_is_caught(aapl):
    metrics = compute_metrics(aapl)
    m = next(m for m in metrics if m.name == "net_margin")
    old_ni = aapl.by_key("net_income:FY2025")
    rev = aapl.by_key("revenue:FY2026")
    m.inputs, m.expr, m.value = (
        [old_ni.id, rev.id],
        f"{old_ni.id} / {rev.id}",
        old_ni.value / rev.value,
    )
    v = verify_metric(m, aapl)
    assert not v.ok and "mixes fiscal years" in v.reason


async def test_expression_must_match_citations(aapl):
    m = next(m for m in compute_metrics(aapl) if m.name == "net_margin")
    m.inputs = m.inputs[:1]
    assert "cites" in verify_metric(m, aapl).reason


async def test_risk_rules_for_loss_making_company(intc):
    audit = run_audit(intc, run_quant(intc, None, 1), None, as_of("INTC"))
    cats = {(f.severity, f.category) for f in audit.flags}
    assert ("high", "profitability") in cats
    assert ("medium", "growth") in cats
    assert ("info", "synthetic_data") in cats


async def test_notable_8k_item_flagged(aapl):
    aapl.evidence.append(
        Evidence(
            id="E999",
            key="filing:x",
            kind="filing",
            label="8-K",
            source="SEC 8-K x",
            as_of=as_of(),
            detail={"form": "8-K", "description": "Item 4.02 Non-Reliance"},
        )
    )
    audit = run_audit(aapl, run_quant(aapl, None, 1), None, as_of())
    assert any(f.category == "filing_event" and f.severity == "high" for f in audit.flags)


async def test_stale_fundamentals_flagged(aapl):
    from datetime import date

    audit = run_audit(aapl, run_quant(aapl, None, 1), None, date(2028, 6, 1))
    assert any(f.category == "staleness" for f in audit.flags)
