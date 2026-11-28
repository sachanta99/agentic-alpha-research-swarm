# agentic-alpha-research-swarm

A **4-agent equity and risk research pipeline** built with LangGraph. It pulls SEC filings, XBRL
financials and FRED macro data through an MCP server
([fin-edgar-mcp-server](https://github.com/sachanta99/fin-edgar-mcp-server)), computes every
metric in Python, has an adversarial auditor re-derive and challenge the work, and writes an
investment brief in which **every figure is cited and checked against its source**.

The language model writes prose and judgement. It never produces a number.

```mermaid
flowchart LR
  start([ticker]) --> ingest
  ingest["Data Ingestion<br/>MCP: SEC EDGAR + FRED<br/>+ market prices"]
  quant["Quant Analyst<br/>metrics in Python<br/>+ bull thesis"]
  audit["Risk and Compliance Auditor<br/>re-derives every metric<br/>+ challenges thesis"]
  memo["Memo Synthesizer<br/>number guard on<br/>every sentence"]
  ingest --> quant --> audit
  audit -- verified --> memo
  audit -. failed checks: recompute .-> quant
  memo --> out([cited memo + audit trail])
```

![The Streamlit app after an offline AAPL run: the agent graph with all four agents done, a per-agent log, summary metrics (research view neutral, 16/16 metrics verified, 4 auditor flags, 0 guard rejections) and the start of the cited memo](docs/ui-overview.png)

## The four agents

| Agent | What it does | Model? |
| --- | --- | --- |
| **Data Ingestion** | Calls `get_company_financials`, `search_sec_filings` and `get_macro_indicator` on fin-edgar over MCP (stdio), plus a Yahoo Finance quote and 1-year price history. Every value becomes an evidence item `E1, E2, …` with its accession number or series id and URL. Failed calls become explicit gaps; the run continues. | No |
| **Quant Analyst** | Computes 16 metrics in Python (growth, CAGR, margins, cash conversion, ROE, leverage, P/E, P/S, cash-flow yield, earnings-yield spread vs the 10-year Treasury, 1y return, volatility, drawdown). Each metric `M1, M2, …` records its formula, an arithmetic expression over evidence ids, and its fiscal period. Then writes a **bull thesis** citing those ids. | Thesis only |
| **Risk & Compliance Auditor** | Re-derives every metric: re-evaluates its expression from the cited evidence, recomputes price metrics independently, and checks fiscal years line up. Failures go **back to the quant agent** (at most two passes); metrics that never verify are barred from the memo. Applies risk rules (net loss, falling revenue, leverage, earnings quality, valuation, volatility, stale data, restatements, notable 8-K items, data gaps) and **challenges each thesis point** as supported, overstated or unsupported. | Challenge only |
| **Memo Synthesizer** | Writes the brief from verified data, the reviewed thesis and the auditor's findings, with a stance (constructive, neutral or cautious). A **number guard** rejects any draft with an uncited figure, a figure that doesn't match evidence or a verified metric, or a citation to an unknown or unverified id. One retry with the exact issues; then a deterministic template memo. | Prose only |

## How it avoids wrong numbers

- **Numbers come from code, not the model.** Metrics are computed in Python from evidence values;
  the model sees them already formatted and is told to copy them exactly.
- **Every metric is reproducible.** `M3 = E11 / E1` is stored with the metric. The auditor
  re-evaluates it with a small arithmetic-only evaluator (no `eval`) and compares.
- **Period alignment is enforced.** A margin that divides FY2025 income by FY2026 revenue fails;
  growth metrics must span exactly 1 or 3 fiscal years.
- **Ratios over losses are "not meaningful",** not negative P/Es, and the loss is flagged instead.
- **The number guard checks every sentence.** Each figure must sit in a sentence with a citation
  and match a known value at its displayed precision: `15.1%` matches 0.1506, `16%` does not;
  `$478.8B` matches 478,834,000,000, `$480B` does not.
- **Fault injection tests prove it.** Tests tamper with metrics, mismatch periods, script a model
  that invents figures or cites unverified metrics, and check that none of it reaches the memo.

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sachanta99/agentic-alpha-research-swarm
cd agentic-alpha-research-swarm
uv sync
uv run alpha-swarm research AAPL --offline --no-llm
```

Offline runs replay **real SEC EDGAR and FRED responses recorded from fin-edgar** (AAPL, MSFT,
INTC) with a real recorded quote. Only the 1-year price path is synthetic, and the memo says so.

### With Claude

```bash
cp .env.example .env      # add ANTHROPIC_API_KEY
uv run alpha-swarm research AAPL --offline
```

Claude (default `claude-sonnet-5-5`, override with `ALPHA_SWARM_MODEL`) then writes the bull
thesis, the auditor's challenge and the memo, all through schema-constrained (Pydantic) output.

### Live data

Clone and configure [fin-edgar-mcp-server](https://github.com/sachanta99/fin-edgar-mcp-server)
(its `.env` holds the FRED key and SEC contact) **next to this repo**, then run without
`--offline`:

```text
projects/
  agentic-alpha-research-swarm/   <- run from here
  fin-edgar-mcp-server/           <- found automatically
```

```bash
uv run alpha-swarm research NVDA
```

If fin-edgar lives elsewhere, set `FIN_EDGAR_DIR=/path/to/fin-edgar-mcp-server` in `.env` (or
the environment). Without it, live mode stops before the run with a clear message, and the web
UI warns in the sidebar.

The swarm starts fin-edgar over stdio exactly as Claude Desktop does
(`uv --directory … run --env-file … fin-edgar-mcp`) and talks to it with the MCP Python SDK.

### Web UI

```bash
uv run streamlit run src/alpha_swarm/ui.py
```

Pick a ticker and watch each agent hand off on the live Mermaid graph (green = done,
amber = running, including loops back to the quant agent). Tabs show the memo, the metrics with
formulas and verification status, the auditor's flags and thesis review, the evidence with
source links, and the full trace.

![The Auditor tab for Intel: flags (net loss, falling revenue, earnings yield below the 10-year Treasury, restatement, data gap), the bull-thesis review, and the verification table showing each metric's reported and recomputed values](docs/ui-auditor.png)

## Output

![CLI run for INTC: one line per agent, ending with research view cautious and the paths of the memo and audit trail](docs/cli.png)

Each run writes `runs/<TICKER>-<timestamp>/`:

- `memo.md`: the brief, a metrics table (formula, inputs, verified), an evidence table with
  source links, data gaps, and how each agent contributed.
- `run.json`: the full audit trail: every upstream call with arguments, timings and source URLs,
  all evidence, metrics, verifications, flags, the thesis and its review, rejected-draft issues,
  and a per-node trace.
- `graph.mmd`: the agent graph.

Excerpt from `alpha-swarm research AAPL --offline --no-llm`:

> **Financial performance.** Revenue for FY2026 was $478.8B [E1]. That is 15.1% [M1] year over
> year and 7.7% [M2] a year over three years. Margins: operating margin 33.0% [M3], net margin
> 27.6% [M4], operating cash flow margin 30.3% [M5].
>
> | Id | Metric | Value | Formula | Inputs | Verified |
> | --- | --- | --- | --- | --- | --- |
> | M1 | Revenue growth (YoY) | 15.1% | revenue / prior-year revenue - 1 | E1, E2 | yes |
>
> | Id | Item | Value | Source |
> | --- | --- | --- | --- |
> | E1 | Revenue FY2026 | $478.8B | SEC 10-K 0000320193-26-000026 (link to the filing) |

## Commands

```text
alpha-swarm research TICKER [--offline] [--no-llm] [--out runs] [--quiet]
alpha-swarm graph        # print the Mermaid graph
alpha-swarm fixtures     # tickers available offline
```

## Project layout

```text
src/alpha_swarm/
  agents/ingestion.py   Data Ingestion agent (MCP + market data -> evidence)
  agents/quant.py       Quant Analyst (metrics in Python, bull thesis)
  agents/auditor.py     Risk & Compliance Auditor (re-derivation, rules, challenge)
  agents/memo.py        Memo Synthesizer (guarded drafts, template fallback, Markdown)
  graph.py              LangGraph state graph with the audit -> quant loop
  guard.py              number and citation guard
  sources.py            fin-edgar MCP client, Yahoo Finance, offline fixtures
  llm.py                Claude via langchain-anthropic, typed output
  cli.py, runner.py     command line, run assembly and saving
  ui.py                 Streamlit app
  fixtures/             recorded fin-edgar responses (AAPL, MSFT, INTC)
scripts/record_fixture.py   re-record fixtures from a live fin-edgar
```

## Development

```bash
uv run pytest            # 56 offline tests, about 2 s
uv run pytest -m live    # live MCP + Yahoo run (needs FIN_EDGAR_DIR and network)
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

CI runs lint, `mypy --strict` and the tests on Python 3.11 to 3.13.

## Limitations

- fin-edgar exposes 9 standard XBRL metrics; there is no capex, so cash-flow metrics use operating
  cash flow rather than free cash flow.
- 8-K item detection depends on the filing description EDGAR returns, which is often just "8-K".
- Yahoo Finance data comes through the unofficial `yfinance` library.
- P/E uses the latest fiscal-year EPS with today's price, not trailing-twelve-month EPS.
- For research and demonstration only. Not investment advice.

## License

Apache-2.0
