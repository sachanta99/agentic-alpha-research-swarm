"""Command line: `alpha-swarm research AAPL`, `alpha-swarm graph`, `alpha-swarm fixtures`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from .config import Settings
from .graph import mermaid
from .runner import make_deps, run_swarm, save_run
from .sources import SourceError, available_fixtures


def _print_update(node: str, update: dict[str, Any]) -> None:
    for ev in update.get("trace", []):
        print(f"  [{ev.node:>6}] {ev.summary}  ({ev.duration_ms:,.0f} ms)", flush=True)


def research(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    ticker = args.ticker.upper()
    try:
        deps = make_deps(ticker, offline=args.offline, settings=settings, use_llm=not args.no_llm)
    except (SourceError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    mode = "offline (recorded SEC/FRED data, synthetic prices)" if args.offline else "live"
    llm = deps.llm.name if deps.llm else "none (deterministic templates)"
    print(f"alpha-swarm: {ticker} · {mode} · LLM: {llm}")
    state = asyncio.run(run_swarm(ticker, deps, None if args.quiet else _print_update))
    out = save_run(state, Path(args.out))
    memo = state["memo"]
    print(f"\nResearch view: {memo.draft.stance}. Memo: {out / 'memo.md'}")
    print(f"Audit trail: {out / 'run.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alpha-swarm", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("research", help="Run the 4-agent pipeline for a ticker.")
    r.add_argument("ticker")
    r.add_argument("--offline", action="store_true", help="Use recorded data; no network.")
    r.add_argument(
        "--no-llm", action="store_true", help="Deterministic templates instead of Claude."
    )
    r.add_argument("--out", default="runs", help="Output folder (default: runs).")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=research)
    g = sub.add_parser("graph", help="Print the agent graph as Mermaid.")
    g.set_defaults(func=lambda a: print(mermaid()) or 0)
    f = sub.add_parser("fixtures", help="List tickers available offline.")
    f.set_defaults(func=lambda a: print("\n".join(available_fixtures())) or 0)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
