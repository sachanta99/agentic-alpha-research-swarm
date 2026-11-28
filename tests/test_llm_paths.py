"""The model-driven paths, with a scripted fake model: guard rejections, retries, fallbacks."""

from alpha_swarm.agents.auditor import run_audit
from alpha_swarm.agents.memo import write_memo
from alpha_swarm.agents.quant import run_quant
from alpha_swarm.models import (
    BullThesis,
    Counterpoint,
    MemoDraft,
    MemoSection,
    PointReview,
    ThesisChallenge,
    ThesisPoint,
)

from .conftest import FakeLLM, as_of


def _ids(quant):
    return {m.name: m.id for m in quant.metrics}


def good_thesis(quant):
    i = _ids(quant)
    return BullThesis(
        summary=f"Growth and margins are strong [{i['revenue_growth_yoy']}].",
        points=[
            ThesisPoint(
                claim=f"Revenue grew 15.1% [{i['revenue_growth_yoy']}].",
                citations=[i["revenue_growth_yoy"]],
            ),
            ThesisPoint(
                claim=f"Operating margin is 33.0% [{i['operating_margin']}].",
                citations=[i["operating_margin"]],
            ),
        ],
    )


def draft(body):
    return MemoDraft(
        title="Apple brief",
        stance="neutral",
        stance_rationale="Balanced view.",
        sections=[
            MemoSection(heading="Summary", body=body),
            MemoSection(heading="Risks", body="Valuation is full."),
            MemoSection(heading="Gaps", body="None."),
        ],
    )


async def test_llm_thesis_with_fabricated_number_is_rejected_by_auditor(aapl):
    base = run_quant(aapl, None, 1)
    i = _ids(base)
    bad = BullThesis(
        summary="Strong quarter.",
        points=[
            ThesisPoint(
                claim=f"Revenue grew 22.0% [{i['revenue_growth_yoy']}].",
                citations=[i["revenue_growth_yoy"]],
            )
        ],
    )
    llm = FakeLLM({BullThesis: [bad], ThesisChallenge: [RuntimeError("down")]})
    quant = run_quant(aapl, llm, 1)
    assert quant.thesis_author == "fake-llm"
    audit = run_audit(aapl, quant, llm, as_of())
    assert audit.challenge.reviews[0].verdict == "unsupported"
    assert audit.challenge_author == "template"  # model failed, rules took over
    assert any(f.category == "thesis_unsupported" for f in audit.flags)
    memo = write_memo(aapl, quant, audit, None)
    assert "22.0%" not in memo.markdown  # the fabricated figure never reaches the reader


async def test_llm_challenge_accepted_when_grounded(aapl):
    base = run_quant(aapl, None, 1)
    i = _ids(base)
    challenge = ThesisChallenge(
        reviews=[
            PointReview(
                point_index=0,
                verdict="supported",
                reason=f"Matches [{i['revenue_growth_yoy']}].",
                citations=[i["revenue_growth_yoy"]],
            ),
            PointReview(
                point_index=1,
                verdict="overstated",
                reason=f"Margin of 33.0% [{i['operating_margin']}] may not persist.",
            ),
        ],
        counterpoints=[
            Counterpoint(claim=f"P/E is high [{i['pe_ratio']}].", citations=[i["pe_ratio"]])
        ],
    )
    llm = FakeLLM({BullThesis: [good_thesis(base)], ThesisChallenge: [challenge]})
    quant = run_quant(aapl, llm, 1)
    audit = run_audit(aapl, quant, llm, as_of())
    assert audit.challenge_author == "fake-llm"
    assert [r.verdict for r in audit.challenge.reviews] == ["supported", "overstated"]


async def test_llm_challenge_with_bad_figures_falls_back(aapl):
    base = run_quant(aapl, None, 1)
    challenge = ThesisChallenge(
        reviews=[
            PointReview(point_index=0, verdict="supported", reason="Fine."),
            PointReview(point_index=1, verdict="supported", reason="Margins are 55.5% [M3]."),
        ],
        counterpoints=[],
    )
    llm = FakeLLM({BullThesis: [good_thesis(base)], ThesisChallenge: [challenge]})
    audit = run_audit(aapl, run_quant(aapl, llm, 1), llm, as_of())
    assert audit.challenge_author == "template"


async def test_memo_retry_after_guard_rejection(aapl):
    quant = run_quant(aapl, None, 1)
    audit = run_audit(aapl, quant, None, as_of())
    i = _ids(quant)
    bad = draft(f"Revenue grew 19.9% [{i['revenue_growth_yoy']}] and margins are huge.")
    good = draft(f"Revenue grew 15.1% [{i['revenue_growth_yoy']}].")
    llm = FakeLLM({MemoDraft: [bad, good]})
    memo = write_memo(aapl, quant, audit, llm)
    assert memo.author == "fake-llm" and memo.attempts == 2
    assert any(x.kind == "ungrounded_number" for x in memo.guard_issues_fixed)
    retry_prompt = llm.prompts[-1][1]
    assert "rejected by the number guard" in retry_prompt and "19.9%" in retry_prompt


async def test_memo_falls_back_to_template_after_two_bad_drafts(aapl):
    quant = run_quant(aapl, None, 1)
    audit = run_audit(aapl, quant, None, as_of())
    bad = draft("Apple will earn $999.9B next year [E1].")
    memo = write_memo(aapl, quant, audit, FakeLLM({MemoDraft: [bad, bad]}))
    assert memo.author == "template" and memo.attempts == 3
    assert "$999.9B" not in memo.markdown


async def test_memo_cannot_cite_unverified_metric(aapl):
    def hook(metrics, n):
        for m in metrics:
            if m.name == "roe":
                m.value *= 2
        return metrics

    quant = run_quant(aapl, None, 2, hook)
    audit = run_audit(aapl, quant, None, as_of())
    roe = quant.by_name("roe")
    sneaky = draft(f"Return on equity is excellent [{roe.id}].")
    memo = write_memo(aapl, quant, audit, FakeLLM({MemoDraft: [sneaky, sneaky]}))
    assert memo.author == "template"
    assert any(x.kind == "unverified_citation" for x in memo.guard_issues_fixed)
    assert f"| {roe.id} | Return on equity | excluded |" in memo.markdown


async def test_model_failures_are_recorded_not_swallowed(aapl):
    llm = FakeLLM(
        {
            BullThesis: [RuntimeError("thesis down")],
            ThesisChallenge: [RuntimeError("challenge down")],
            MemoDraft: [RuntimeError("memo down")],
        }
    )
    quant = run_quant(aapl, llm, 1)
    audit = run_audit(aapl, quant, llm, as_of())
    memo = write_memo(aapl, quant, audit, llm)
    assert quant.thesis_author == "template" and "thesis down" in quant.llm_errors[0]
    assert "challenge down" in audit.llm_errors[0]
    assert "memo down" in memo.llm_errors[0] and memo.author == "template"
    assert "Model calls that failed or were rejected" in memo.markdown


def test_describe_error_redacts_keys():
    from alpha_swarm.llm import describe_error

    msg = describe_error(ValueError("bad key sk-ant-api03-abcDEF_123-xyz\nmore"))
    assert "sk-***" in msg and "abcDEF" not in msg and "\n" not in msg
