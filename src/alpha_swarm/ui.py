"""Streamlit front end: `uv run streamlit run src/alpha_swarm/ui.py`."""

from __future__ import annotations

import asyncio
import html
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from alpha_swarm.config import Settings
from alpha_swarm.fmt import fmt
from alpha_swarm.graph import NODES, mermaid
from alpha_swarm.runner import make_deps, run_swarm
from alpha_swarm.sources import SourceError, available_fixtures

MERMAID_JS = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs"


def render_mermaid(code: str, height: int = 150) -> None:
    components.html(
        f'<pre class="mermaid" style="margin:0">{html.escape(code)}</pre>'
        f'<script type="module">import mermaid from "{MERMAID_JS}";'
        'mermaid.initialize({startOnLoad:true, theme:"neutral", flowchart:{curve:"basis"}});</script>',
        height=height,
    )


st.set_page_config(page_title="alpha-swarm", page_icon="📈", layout="wide")
settings = Settings.from_env()

with st.sidebar:
    st.header("alpha-swarm")
    st.caption("4-agent equity and risk research with cited, auditable output.")
    mode = st.radio(
        "Data", ["Offline (recorded)", "Live"], help="Live needs FIN_EDGAR_DIR and network."
    )
    offline = mode.startswith("Offline")
    if not offline:
        if settings.fin_edgar_dir is None:
            st.warning(
                "Live mode needs fin-edgar-mcp-server: set FIN_EDGAR_DIR in .env, or clone it "
                "next to this repo."
            )
        else:
            st.caption(f"fin-edgar: {settings.fin_edgar_dir}")
    if offline:
        ticker = st.selectbox("Ticker", available_fixtures())
    else:
        ticker = st.text_input("Ticker", "AAPL").strip().upper()
    has_key = settings.anthropic_api_key is not None
    use_llm = st.checkbox(
        f"Use Claude ({settings.model})" if has_key else "Use Claude (set ANTHROPIC_API_KEY)",
        value=has_key,
        disabled=not has_key,
    )
    run = st.button("Run research", type="primary", use_container_width=True)
    st.divider()
    st.caption("Not investment advice. Every figure links back to its SEC, FRED or market source.")

st.title("Equity & risk research swarm")
graph_box = st.empty()
with graph_box.container():
    render_mermaid(mermaid())
log_box = st.container()

if run and ticker:
    try:
        deps = make_deps(ticker, offline=offline, settings=settings, use_llm=use_llm)
    except (SourceError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()
    done: list[str] = []

    def on_update(node: str, update: dict[str, Any]) -> None:
        if node not in done:
            done.append(node)
        audit = update.get("audit")
        nxt = (
            "quant"
            if (node == "audit" and audit is not None and audit.send_back)
            else (NODES[NODES.index(node) + 1] if node != "memo" and node in NODES else None)
        )
        with graph_box.container():
            render_mermaid(mermaid(active=nxt, done=tuple(n for n in done if n != nxt)))
        for ev in update.get("trace", []):
            log_box.write(f"**{ev.node}** · {ev.summary} · {ev.duration_ms:,.0f} ms")

    with st.spinner(f"Researching {ticker}…"):
        st.session_state["result"] = asyncio.run(run_swarm(ticker, deps, on_update))

state = st.session_state.get("result")
if state:
    memo, quant, audit, bundle = state["memo"], state["quant"], state["audit"], state["bundle"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Research view", memo.draft.stance)
    c2.metric("Metrics verified", f"{len(audit.verified_ids)}/{len(audit.verifications)}")
    c3.metric("Auditor flags", len(audit.flags))
    c4.metric("Guard rejections", len(memo.guard_issues_fixed))
    tabs = st.tabs(["Memo", "Metrics", "Auditor", "Evidence", "Trace"])
    with tabs[0]:
        st.markdown(memo.markdown)
    with tabs[1]:
        st.dataframe(
            [
                {
                    "id": m.id,
                    "metric": m.label,
                    "value": fmt(m.value, m.unit),
                    "formula": m.formula,
                    "inputs": ", ".join(m.inputs),
                    "verified": m.id in audit.verified_ids,
                    "note": m.note or "",
                }
                for m in quant.metrics
            ],
            use_container_width=True,
            hide_index=True,
        )
    with tabs[2]:
        st.subheader("Flags")
        for f in audit.flags:
            st.write(f"**{f.severity}** · {f.category.replace('_', ' ')}: {f.finding}")
        st.subheader("Bull thesis review")
        for r in audit.challenge.reviews:
            st.write(f"**{r.verdict}** · {quant.thesis.points[r.point_index].claim} — {r.reason}")
        st.subheader("Verification")
        st.dataframe(
            [v.model_dump() for v in audit.verifications], use_container_width=True, hide_index=True
        )
    with tabs[3]:
        st.dataframe(
            [
                {
                    "id": e.id,
                    "item": e.label,
                    "value": fmt(e.value, e.unit) if e.value is not None else "",
                    "source": e.source,
                    "url": e.url or "",
                }
                for e in bundle.evidence
            ],
            use_container_width=True,
            hide_index=True,
            column_config={"url": st.column_config.LinkColumn("url")},
        )
    with tabs[4]:
        for ev in state["trace"]:
            with st.expander(f"{ev.node} · {ev.summary}"):
                st.json(ev.model_dump(mode="json"))
