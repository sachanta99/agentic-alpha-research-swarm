import pytest

from alpha_swarm.fmt import eval_expr, expr_names, fmt
from alpha_swarm.guard import GuardContext, check_text, extract_figures, figure_is_grounded


def test_eval_expr_arithmetic():
    assert eval_expr("(E1 / E2) ** (1 / 3) - 1", {"E1": 8.0, "E2": 1.0}) == pytest.approx(1.0)
    assert eval_expr("-E1 + 2 * E2", {"E1": 1.0, "E2": 3.0}) == 5.0
    assert expr_names("E3 / E1 - E3") == ["E1", "E3"]


@pytest.mark.parametrize("bad", ["__import__('os')", "E1.real", "[E1]", "E1 if E2 else 0"])
def test_eval_expr_rejects_non_arithmetic(bad):
    with pytest.raises((ValueError, KeyError)):
        eval_expr(bad, {"E1": 1.0, "E2": 2.0})


def test_eval_expr_unknown_name():
    with pytest.raises(KeyError):
        eval_expr("E9 + 1", {"E1": 1.0})


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (0.1506, "pct", "15.1%"),
        (478_834_000_000, "USD", "$478.8B"),
        (5.21e12, "USD", "$5.21T"),
        (27.8123, "x", "27.8x"),
        (4.85, "Percent", "4.85%"),
        (7.46, "USD/shares", "$7.46"),
        (None, "pct", "n/a"),
        (-267_000_000, "USD", "-$267.0M"),
    ],
)
def test_fmt(value, unit, text):
    assert fmt(value, unit) == text


def test_extract_figures_skips_non_figures():
    text = (
        "In FY2026 the 10-K (0000320193-26-000026, filed 2026-10-31) under Item 2.02 and CIK 320193 "
        "covered 5 years; DGS10 and 10y yields; [M12] [E3]."
    )
    assert extract_figures(text) == []


def test_extract_figures_parses_units():
    figs = {
        f.text: f for f in extract_figures("Revenue $478.8B, up 15.1%, P/E 27.8x, -1.3% spread")
    }
    assert figs["$478.8B"].value == pytest.approx(478.8e9)
    assert figs["15.1%"].is_pct and figs["15.1%"].value == pytest.approx(15.1)
    assert figs["27.8x"].value == pytest.approx(27.8)
    assert "-1.3%" in figs


def test_grounding_respects_displayed_precision():
    values = [(0.1506, "pct"), (478_834_000_000, "USD"), (4.85, "Percent")]
    ok = lambda t: figure_is_grounded(extract_figures(t)[0], values)  # noqa: E731
    assert ok("15.1%") and ok("15%") and ok("$478.8B") and ok("$479B") and ok("4.85%")
    assert not ok("15.3%")
    assert not ok("$480B")
    assert not ok("$478.0B")
    assert not ok("16%")


def _ctx():
    return GuardContext(
        values=[(0.1506, "pct"), (478_834_000_000, "USD")],
        evidence_ids={"E1"},
        metric_ids={"M1", "M2"},
        verified_metric_ids={"M1"},
    )


def test_check_text_clean():
    assert check_text("Revenue was $478.8B [E1], up 15.1% [M1].", "s", _ctx()) == []


def test_check_text_catches_each_issue_kind():
    issues = check_text(
        "Revenue grew 15.1% [M7]. Margins hit 41.0% [M1]. Growth was 15.1% last year. "
        "Leverage looks fine [M2].",
        "s",
        _ctx(),
    )
    kinds = [(i.kind, i.detail.split()[0]) for i in issues]
    assert ("unknown_citation", "M7") in kinds
    assert ("unverified_citation", "M2") in kinds
    assert ("ungrounded_number", "41.0%") in kinds
    assert any(k == "uncited" for k, _ in kinds)


def test_multi_citation_block_is_parsed():
    assert check_text("Up 15.1% [M1, E1].", "s", _ctx()) == []
