import json
import os
from types import SimpleNamespace

import pytest

from alpha_swarm.agents.memo import guard_draft
from alpha_swarm.cli import main
from alpha_swarm.config import Settings
from alpha_swarm.graph import build_graph, mermaid
from alpha_swarm.guard import GuardContext
from alpha_swarm.runner import make_deps, run_swarm, save_run
from alpha_swarm.sources import FinEdgarMCP, SourceError, available_fixtures, fixture_path

from .conftest import fixture_deps


@pytest.mark.parametrize("ticker", ["AAPL", "MSFT", "INTC"])
async def test_end_to_end_offline(ticker):
    updates = []
    state = await run_swarm(ticker, fixture_deps(ticker), lambda n, u: updates.append(n))
    assert updates == ["ingest", "quant", "audit", "memo"]
    assert [t.node for t in state["trace"]] == updates
    memo = state["memo"]
    ctx = GuardContext.build(state["bundle"], state["quant"], verified=state["audit"].verified_ids)
    assert guard_draft(memo.draft, ctx) == []
    assert memo.markdown.startswith("# ") and "Not investment advice" in memo.markdown


async def test_auditor_loop_sends_work_back_to_quant():
    calls = []

    def hook(metrics, n):
        calls.append(n)
        if n == 1:
            next(m for m in metrics if m.name == "net_margin").value = 0.99
        return metrics

    state = await run_swarm("AAPL", fixture_deps("AAPL", hook=hook))
    assert calls == [1, 2]
    assert [t.node for t in state["trace"]] == [
        "ingest",
        "quant",
        "audit",
        "quant",
        "audit",
        "memo",
    ]
    assert state["audit"].unverified == [] and state["quant"].pass_number == 2


async def test_persistent_fault_ends_after_two_passes():
    def hook(metrics, n):
        next(m for m in metrics if m.name == "net_margin").value = 0.99
        return metrics

    state = await run_swarm("AAPL", fixture_deps("AAPL", hook=hook))
    nodes = [t.node for t in state["trace"]]
    assert nodes.count("quant") == 2 and nodes[-1] == "memo"
    assert state["audit"].unverified == [state["quant"].by_name("net_margin").id]
    assert "99.0%" not in state["memo"].markdown


def test_cli_offline_run_writes_artifacts(tmp_path, capsys):
    rc = main(["research", "aapl", "--offline", "--no-llm", "--out", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Research view:" in out and "[ audit]" in out
    run_dir = next(tmp_path.iterdir())
    assert {p.name for p in run_dir.iterdir()} == {"memo.md", "run.json", "graph.mmd"}
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert [t["node"] for t in run["trace"]] == ["ingest", "quant", "audit", "memo"]


def test_cli_unknown_fixture_is_a_clean_error(capsys):
    assert main(["research", "ZZZZ", "--offline", "--no-llm"]) == 2
    assert "No offline fixture" in capsys.readouterr().err


def test_cli_graph_and_fixtures(capsys):
    assert main(["graph"]) == 0
    assert "audit -. failed checks: recompute .-> quant" in capsys.readouterr().out
    assert main(["fixtures"]) == 0
    assert "AAPL" in capsys.readouterr().out


def test_langgraph_structure_matches_diagram():
    g = build_graph(fixture_deps("AAPL")).get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    assert {("ingest", "quant"), ("quant", "audit"), ("audit", "quant"), ("audit", "memo")} <= edges
    assert "class quant active" in mermaid(active="quant", done=("ingest",))


def test_fixtures_hold_no_secrets():
    for t in available_fixtures():
        text = fixture_path(t).read_text(encoding="utf-8")
        assert "api_key" not in text and "sk-" not in text


def test_settings(monkeypatch, tmp_path):
    work = tmp_path / "swarm"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "paste-your-key-here")
    monkeypatch.delenv("FIN_EDGAR_DIR", raising=False)
    s = Settings.from_env()
    assert s.anthropic_api_key is None and s.fin_edgar_dir is None
    with pytest.raises(RuntimeError, match="FIN_EDGAR_DIR"):
        s.fin_edgar_command()
    with pytest.raises(RuntimeError, match="FIN_EDGAR_DIR"):
        make_deps("AAPL", offline=False, settings=s, use_llm=False)  # fails before the run

    fin = tmp_path / "fin"
    fin.mkdir()
    monkeypatch.setenv("FIN_EDGAR_DIR", str(fin))
    with pytest.raises(RuntimeError, match="does not look like"):
        Settings.from_env().fin_edgar_command()
    (fin / "pyproject.toml").write_text("[project]\n")
    (fin / ".env").write_text("FRED_API_KEY=x\n")
    _, args = Settings.from_env().fin_edgar_command()
    assert args[-3:-1] == ["--env-file", (fin / ".env").resolve().as_posix()]
    assert args[-1] == "fin-edgar-mcp"


def test_fin_edgar_clone_next_to_repo_is_found(monkeypatch, tmp_path):
    work = tmp_path / "agentic-alpha-research-swarm"
    sibling = tmp_path / "fin-edgar-mcp-server"
    work.mkdir()
    sibling.mkdir()
    (sibling / "pyproject.toml").write_text("[project]\n")
    monkeypatch.chdir(work)
    monkeypatch.delenv("FIN_EDGAR_DIR", raising=False)
    assert Settings.from_env().fin_edgar_dir == sibling.resolve()


def test_dotenv_loader_does_not_override(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text('ALPHA_SWARM_MODEL="from-file"\nANTHROPIC_API_KEY=sk-test\n')
    monkeypatch.setenv("ALPHA_SWARM_MODEL", "from-env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = Settings.from_env()
    assert s.model == "from-env" and s.anthropic_api_key == "sk-test"
    os.environ.pop("ANTHROPIC_API_KEY", None)


async def test_mcp_client_result_handling():
    def result(structured=None, text="", is_error=False):
        return SimpleNamespace(
            structuredContent=structured, isError=is_error, content=[SimpleNamespace(text=text)]
        )

    class Session:
        def __init__(self, r):
            self.r = r

        async def call_tool(self, tool, args):
            return self.r

    assert await FinEdgarMCP(Session(result({"a": 1}))).call("t", {}) == {"a": 1}
    assert await FinEdgarMCP(Session(result(None, '{"b": 2}'))).call("t", {}) == {"b": 2}
    with pytest.raises(SourceError, match="not_found"):
        await FinEdgarMCP(Session(result(None, "[not_found] nope", True))).call("t", {})
    with pytest.raises(SourceError):
        await FinEdgarMCP(Session(result(None, "plain text"))).call("t", {})


def test_save_run_roundtrip(tmp_path):
    import asyncio

    deps = make_deps("MSFT", offline=True, settings=Settings(), use_llm=False)
    state = asyncio.run(run_swarm("MSFT", deps))
    out = save_run(state, tmp_path)
    assert (out / "memo.md").read_text(encoding="utf-8") == state["memo"].markdown


@pytest.mark.live
async def test_live_mcp_and_market():
    settings = Settings.from_env()
    if settings.fin_edgar_dir is None:
        pytest.skip("FIN_EDGAR_DIR not set")
    deps = make_deps("AAPL", offline=False, settings=settings, use_llm=False)
    state = await run_swarm("AAPL", deps)
    assert state["bundle"].gaps == [] and not state["bundle"].prices_synthetic
    assert state["memo"].draft.sections
