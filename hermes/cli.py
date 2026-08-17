"""Hermes command line interface."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import Any

from rich.console import Console
from rich.markup import escape as esc
from rich.panel import Panel
from rich.table import Table

from .agent.runner import Agent, AgentError
from .analysis import analyse_pool, analyse_token, analyse_wallet, explain_move, read_lore
from .config import load_config
from .context import Hermes
from .http import SourceError
from .render import console, render_causal, render_lore, render_pool, render_token, render_wallet
from .watch import Watcher

err_console = Console(stderr=True)

BANNER = "Hermes — Solana onchain intelligence"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes",
        description=BANNER,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  hermes token BONK                 token dossier + risk flags
  hermes why <mint> --hours 12      why did it pump or dump
  hermes wallet <address>           holdings, PnL, smart-money score
  hermes lore <mint>                narrative and social quality
  hermes lp <mint>                  fee APR vs impermanent loss
  hermes ask "is $WIF worth LPing right now?"
  hermes chat                       interactive session
  hermes watch                      poll the watchlist and alert
""",
    )
    parser.add_argument("-c", "--config", help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("token", help="token dossier: price, authorities, holders, risk")
    p.add_argument("token", help="mint address or ticker")
    p.add_argument("--quick", action="store_true", help="skip holder resolution and exit test")

    p = sub.add_parser("why", help="forensic analysis of a pump or dump")
    p.add_argument("token")
    p.add_argument("--hours", type=int, default=6, help="how far back to look (default 6)")
    p.add_argument("--explain", action="store_true", help="add a Claude-written summary")

    p = sub.add_parser("wallet", help="wallet holdings, PnL and smart-money score")
    p.add_argument("address")
    p.add_argument("--limit", type=int, default=100, help="swaps to reconstruct PnL from")

    p = sub.add_parser("lore", help="social narrative around a token")
    p.add_argument("token")
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--explain", action="store_true", help="add a Claude-written read")

    p = sub.add_parser("lp", help="LP economics: fee APR vs impermanent loss")
    p.add_argument("token_or_pair")
    p.add_argument("--fee", type=float, help="actual pool fee tier, e.g. 0.003 for 0.3%%")

    p = sub.add_parser("price", help="quick price and exit-liquidity check")
    p.add_argument("token")
    p.add_argument("--size", type=float, default=1_000.0, help="exit size to test in USD")

    p = sub.add_parser("ask", help="one-shot question to the agent")
    p.add_argument("question", nargs="+")
    p.add_argument("--thinking", action="store_true", help="stream summarised reasoning")

    sub.add_parser("chat", help="interactive agent session")

    p = sub.add_parser("watch", help="poll the watchlist and send alerts")
    p.add_argument("--once", action="store_true", help="run a single pass and exit")

    p = sub.add_parser("watchlist", help="manage tracked tokens and wallets")
    wl = p.add_subparsers(dest="watchlist_command", required=True)
    add = wl.add_parser("add")
    add.add_argument("kind", choices=["token", "wallet"])
    add.add_argument("address")
    add.add_argument("--label")
    rm = wl.add_parser("rm")
    rm.add_argument("kind", choices=["token", "wallet"])
    rm.add_argument("address")
    wl.add_parser("list")

    sub.add_parser("doctor", help="show which data sources are configured")
    sub.add_parser("alerts", help="show recently sent alerts")

    return parser


# --- commands ---------------------------------------------------------------


async def cmd_token(hermes: Hermes, args: argparse.Namespace) -> int:
    report = await analyse_token(hermes, args.token, deep=not args.quick)
    render_token(report)
    return 0


async def cmd_why(hermes: Hermes, args: argparse.Namespace) -> int:
    with console.status("[dim]gathering swaps and liquidity events…[/dim]"):
        report = await explain_move(hermes, args.token, hours=args.hours)

    if args.explain:
        from .models import to_dict

        report.summary = await _narrate(hermes, {"analysis": to_dict(report)})

    render_causal(report)
    return 0


async def cmd_wallet(hermes: Hermes, args: argparse.Namespace) -> int:
    with console.status("[dim]reconstructing trade history…[/dim]"):
        report = await analyse_wallet(hermes, args.address, swap_limit=args.limit)
    render_wallet(report)
    return 0


async def cmd_lore(hermes: Hermes, args: argparse.Namespace) -> int:
    report = await read_lore(hermes, args.token, hours=args.hours)

    if args.explain:
        from .models import to_dict

        report.narrative = await _narrate(hermes, {"lore": to_dict(report)})

    render_lore(report)
    return 0


async def _narrate(hermes: Hermes, evidence: dict[str, Any]) -> str | None:
    """Ask the configured model for a written read. Returns None if unavailable."""
    available, detail = hermes.agent_available()
    if not available:
        err_console.print(
            f"[yellow]agent not configured ({esc(detail)}) — skipping the written read.[/yellow]"
        )
        return None

    agent = None
    try:
        agent = Agent(hermes)
        with console.status("[dim]asking Hermes for a read…[/dim]"):
            return await agent.write_alert(evidence)
    except AgentError as exc:
        err_console.print(f"[yellow]agent unavailable: {esc(str(exc))}[/yellow]")
        return None
    finally:
        if agent is not None:
            await agent.aclose()


def _agent_title(hermes: Hermes) -> str:
    return f"Hermes · {hermes.config.agent.backend}"


async def cmd_lp(hermes: Hermes, args: argparse.Namespace) -> int:
    metrics = await analyse_pool(hermes, args.token_or_pair, fee_rate=args.fee)
    render_pool(metrics)
    return 0


async def cmd_price(hermes: Hermes, args: argparse.Namespace) -> int:
    from .render import pct, usd

    meta = await hermes.dex.resolve(args.token)
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim")
    table.add_column()
    table.add_row("token", f"{meta.symbol or '?'} · {meta.mint}")
    table.add_row("price", usd(meta.price_usd))
    table.add_row("24h", pct(meta.price_change_24h_pct))
    table.add_row("liquidity", usd(meta.liquidity_usd))
    table.add_row("24h volume", usd(meta.volume_24h_usd))

    try:
        depth = await hermes.jupiter.depth_check(meta.mint, usd_size=args.size)
        table.add_row(
            f"exit ${args.size:,.0f}",
            f"receive {usd(depth['received_usd'])} · {depth['slippage_pct']}% slippage "
            f"· impact {depth['price_impact_pct']}%",
        )
    except SourceError as exc:
        table.add_row("exit test", f"[yellow]unavailable: {esc(str(exc))}[/yellow]")

    console.print(Panel(table, title="price", border_style="cyan"))
    return 0


async def cmd_ask(hermes: Hermes, args: argparse.Namespace) -> int:
    question = " ".join(args.question)
    try:
        agent = Agent(hermes, on_tool=_tool_progress)
    except AgentError as exc:
        err_console.print(f"[red]{esc(str(exc))}[/red]")
        return 1

    if args.thinking:
        from dataclasses import replace

        agent.settings = replace(agent.settings, show_thinking=True)

    try:
        answer = await agent.ask(question)
    finally:
        await agent.aclose()

    console.print()
    console.print(Panel(answer, title=_agent_title(hermes), border_style="bold cyan"))
    return 0


async def cmd_chat(hermes: Hermes, _: argparse.Namespace) -> int:
    try:
        agent = Agent(hermes, on_tool=_tool_progress)
    except AgentError as exc:
        err_console.print(f"[red]{esc(str(exc))}[/red]")
        return 1

    console.print(Panel(
        "Ask about tokens, wallets, pools or price moves.\n"
        f"[dim]model: {esc(agent.backend.describe())}[/dim]\n"
        "[dim]/reset clears history · /quit exits[/dim]",
        title=BANNER,
        border_style="cyan",
    ))

    try:
        while True:
            try:
                question = console.input("\n[bold cyan]you ›[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]bye[/dim]")
                return 0

            if not question:
                continue
            if question in {"/quit", "/exit", "/q"}:
                return 0
            if question == "/reset":
                agent.reset()
                console.print("[dim]history cleared[/dim]")
                continue

            try:
                answer = await agent.ask(question)
            except Exception as exc:  # noqa: BLE001 - keep the session alive
                err_console.print(f"[red]error: {esc(str(exc))}[/red]")
                continue
            console.print()
            console.print(Panel(answer, title=_agent_title(hermes), border_style="bold cyan"))
    finally:
        await agent.aclose()


async def cmd_watch(hermes: Hermes, args: argparse.Namespace) -> int:
    watcher = Watcher(hermes, on_event=lambda m: console.print(f"[dim]›[/dim] {esc(m)}"))
    if args.once:
        result = await watcher.run_once()
        for error in result.errors:
            err_console.print(f"[yellow]{esc(error)}[/yellow]")
        console.print(
            f"Checked {result.tokens_checked} token(s), {result.wallets_checked} wallet(s); "
            f"{result.alerts_sent} alert(s) sent."
        )
        return 0

    try:
        await watcher.run_forever()
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")
    return 0


async def cmd_watchlist(hermes: Hermes, args: argparse.Namespace) -> int:
    if args.watchlist_command == "add":
        # Validate before storing so typos surface now, not at 3am in the daemon.
        if args.kind == "token":
            meta = await hermes.dex.resolve(args.address)
            hermes.db.add_watch("token", meta.mint, args.label or meta.symbol)
            console.print(f"[green]watching[/green] {esc(meta.symbol or meta.mint)} ({meta.mint})")
        else:
            hermes.db.add_watch("wallet", args.address, args.label)
            console.print(f"[green]watching wallet[/green] {esc(args.address)}")
        return 0

    if args.watchlist_command == "rm":
        removed = hermes.db.remove_watch(args.kind, args.address)
        console.print(
            f"[green]removed[/green] {args.address}" if removed else "[yellow]not found[/yellow]"
        )
        return 0

    entries = hermes.db.list_watch()
    config_watch = hermes.config.watch
    if not entries and not config_watch.tokens and not config_watch.wallets:
        console.print("[dim]watchlist is empty[/dim]")
        return 0

    table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    table.add_column("kind")
    table.add_column("address")
    table.add_column("label")
    table.add_column("source")
    for entry in entries:
        table.add_row(entry["kind"], entry["address"], entry["label"] or "", "db")
    for token in config_watch.tokens:
        table.add_row("token", token, "", "config")
    for wallet in config_watch.wallets:
        table.add_row("wallet", wallet, "", "config")
    console.print(Panel(table, title="watchlist", border_style="cyan"))
    return 0


async def cmd_doctor(hermes: Hermes, _: argparse.Namespace) -> int:
    caps = hermes.capabilities()
    table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    table.add_column("capability")
    table.add_column("status")
    table.add_column("needs")

    _, agent_detail = hermes.agent_available()
    needs = {
        "swap_forensics": "HELIUS_API_KEY",
        "lore": "X_BEARER_TOKEN",
        "agent": agent_detail,
        "telegram_alerts": "TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID",
        "smart_money": "enable_gmgn: true in config",
    }
    for name, ok in caps.items():
        table.add_row(
            name,
            "[green]ready[/green]" if ok else "[yellow]unavailable[/yellow]",
            "" if ok else needs.get(name, ""),
        )
    console.print(Panel(table, title="configuration", border_style="cyan"))
    console.print(f"  [dim]RPC:[/dim] {hermes.config.helius_rpc_url.split('?')[0]}")
    console.print(f"  [dim]database:[/dim] {hermes.config.db_path}")
    agent_ok, agent_detail = hermes.agent_available()
    console.print(
        f"  [dim]agent backend:[/dim] {hermes.config.agent.backend} — {esc(agent_detail)}"
        + ("" if agent_ok else " [yellow](not configured)[/yellow]")
    )
    if hermes.config.agent.backend == "hermes":
        console.print(
            "  [dim]note:[/dim] a reachability check needs a real call — try "
            "[dim]hermes ask \"hi\"[/dim]"
        )
    return 0


async def cmd_alerts(hermes: Hermes, _: argparse.Namespace) -> int:
    import datetime as dt

    rows = hermes.db.recent_alerts(20)
    if not rows:
        console.print("[dim]no alerts sent yet[/dim]")
        return 0
    table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    table.add_column("when")
    table.add_column("kind")
    table.add_column("address")
    for row in rows:
        when = dt.datetime.fromtimestamp(row["sent_at"], tz=dt.timezone.utc)
        table.add_row(when.strftime("%m-%d %H:%M"), row["kind"], row["address"])
    console.print(Panel(table, title="recent alerts", border_style="cyan"))
    return 0


COMMANDS = {
    "token": cmd_token,
    "why": cmd_why,
    "wallet": cmd_wallet,
    "lore": cmd_lore,
    "lp": cmd_lp,
    "price": cmd_price,
    "ask": cmd_ask,
    "chat": cmd_chat,
    "watch": cmd_watch,
    "watchlist": cmd_watchlist,
    "doctor": cmd_doctor,
    "alerts": cmd_alerts,
}


def _tool_progress(name: str, args: dict[str, Any] | None) -> None:
    if args is None:
        return
    detail = ", ".join(f"{k}={v}" for k, v in args.items() if v is not None)
    console.print(f"[dim]  ⚒ {esc(name)}({esc(detail)})[/dim]")


async def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]config error: {esc(str(exc))}[/red]")
        return 2

    async with Hermes(config) as hermes:
        try:
            return await COMMANDS[args.command](hermes, args)
        except (SourceError, AgentError) as exc:
            # Both carry an actionable message; a traceback would bury it.
            err_console.print(f"[red]{esc(str(exc))}[/red]")
            return 1
        except KeyboardInterrupt:
            return 130


def main() -> None:
    try:
        sys.exit(asyncio.run(run()))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
