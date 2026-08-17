"""Terminal rendering for the CLI. Kept separate from analysis so the same
reports can be formatted for Telegram, HTML or anything else later.
"""

from __future__ import annotations

from datetime import timezone

from rich.console import Console, Group
from rich.markup import escape as esc
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .models import (
    CausalReport,
    Direction,
    LoreReport,
    PoolMetrics,
    Severity,
    TokenReport,
    WalletReport,
    utcnow,
)

console = Console()

SEVERITY_STYLE = {
    Severity.LOW: "dim",
    Severity.MEDIUM: "yellow",
    Severity.HIGH: "bold orange3",
    Severity.CRITICAL: "bold red",
}


def usd(value: float | None) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1_000_000_000:
        return f"${value/1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value/1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value/1_000:,.1f}k"
    if abs(value) >= 0.01:
        return f"${value:,.2f}"
    return f"${value:.10f}".rstrip("0")


def pct(value: float | None) -> Text:
    if value is None:
        return Text("—", style="dim")
    style = "green" if value > 0 else "red" if value < 0 else "dim"
    return Text(f"{value:+.2f}%", style=style)


def short(address: str, keep: int = 6) -> str:
    return f"{address[:keep]}…{address[-keep:]}" if len(address) > keep * 2 + 1 else address


def risk_style(score: int) -> str:
    if score >= 60:
        return "bold red"
    if score >= 35:
        return "orange3"
    if score >= 15:
        return "yellow"
    return "green"


# --- token ------------------------------------------------------------------


def render_token(report: TokenReport) -> None:
    meta = report.meta
    header = Table.grid(padding=(0, 2))
    header.add_column(style="dim")
    header.add_column()

    title = f"{meta.symbol or '?'} — {meta.name or 'unknown'}"
    header.add_row("mint", meta.mint)
    header.add_row("price", Text(usd(meta.price_usd)))
    header.add_row(
        "change",
        Text.assemble(
            "5m ", pct(meta.price_change_5m_pct), "   1h ", pct(meta.price_change_1h_pct),
            "   24h ", pct(meta.price_change_24h_pct),
        ),
    )
    header.add_row("liquidity", usd(meta.liquidity_usd))
    header.add_row("24h volume", usd(meta.volume_24h_usd))
    header.add_row("market cap", usd(meta.market_cap_usd))
    header.add_row("dex / pair", f"{meta.dex or '?'} · {short(meta.pair_address or '—')}")
    if meta.created_at:
        age = utcnow() - meta.created_at.replace(tzinfo=timezone.utc)
        days = age.total_seconds() / 86400
        header.add_row("age", f"{days:.1f} days" if days >= 1 else f"{age.total_seconds()/3600:.1f} hours")
    if meta.socials:
        header.add_row("socials", ", ".join(f"{k}: {v}" for k, v in meta.socials.items()))

    console.print(Panel(header, title=title, border_style="cyan"))

    score_text = Text(f"{report.risk_score}/100", style=risk_style(report.risk_score))
    if report.risk_flags:
        flags = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        flags.add_column("severity")
        flags.add_column("flag")
        flags.add_column("detail", overflow="fold")
        for flag in sorted(
            report.risk_flags, key=lambda f: list(Severity).index(f.severity), reverse=True
        ):
            flags.add_row(
                Text(flag.severity.value.upper(), style=SEVERITY_STYLE[flag.severity]),
                flag.code,
                flag.detail,
            )
        console.print(
            Panel(flags, title=Text.assemble("risk ", score_text), border_style="red")
        )
    else:
        console.print(
            Panel(
                Text("No risk flags raised by the automated checks.", style="green"),
                title=Text.assemble("risk ", score_text),
                border_style="green",
            )
        )

    if report.top_holders:
        holders = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        holders.add_column("#", justify="right")
        holders.add_column("holder")
        holders.add_column("amount", justify="right")
        holders.add_column("% supply", justify="right")
        holders.add_column("label")
        for i, holder in enumerate(report.top_holders[:10], 1):
            holders.add_row(
                str(i),
                short(holder.address, 8),
                f"{holder.amount:,.0f}",
                f"{holder.pct_of_supply:.2f}%",
                holder.label or "",
            )
        subtitle = (
            f"top-10 non-pool concentration: {report.concentration_pct}%"
            if report.concentration_pct is not None
            else ""
        )
        console.print(Panel(holders, title="holders", subtitle=subtitle, border_style="dim"))

    for note in report.notes:
        console.print(f"  [dim]·[/dim] {esc(note)}")


# --- causality --------------------------------------------------------------


def render_causal(report: CausalReport) -> None:
    anomaly = report.anomaly
    if anomaly:
        arrow = "▲" if anomaly.direction == Direction.PUMP else "▼"
        style = "green" if anomaly.direction == Direction.PUMP else "red"
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="dim")
        summary.add_column()
        summary.add_row("move", Text(f"{arrow} {anomaly.pct_change:+.2f}%", style=style))
        summary.add_row("window", f"{anomaly.window_minutes:.0f} minutes")
        summary.add_row("price", f"{usd(anomaly.price_start)} → {usd(anomaly.price_end)}")
        summary.add_row("volume", f"{usd(anomaly.volume)} ({anomaly.volume_ratio:.1f}× normal)")
        summary.add_row("z-score", f"{anomaly.zscore:.2f}")
        summary.add_row(
            "severity",
            Text(anomaly.severity.value.upper(), style=SEVERITY_STYLE[anomaly.severity]),
        )
        console.print(Panel(summary, title="detected move", border_style=style))
    else:
        console.print(
            Panel(
                Text("No statistically significant move found in the window."),
                title="detected move",
                border_style="dim",
            )
        )

    if report.hypotheses:
        blocks = []
        for i, hypothesis in enumerate(report.hypotheses, 1):
            conf = hypothesis.confidence
            conf_style = "bold green" if conf >= 0.7 else "yellow" if conf >= 0.45 else "dim"
            lines = [
                Text.assemble(
                    f"{i}. {hypothesis.label}  ",
                    Text(f"({conf*100:.0f}% confidence)", style=conf_style),
                )
            ]
            for item in hypothesis.evidence:
                lines.append(Text(f"     {item}", style="dim"))
            blocks.append(Group(*lines))
        console.print(Panel(Group(*blocks), title="ranked hypotheses", border_style="cyan"))

    _render_movers("top sellers", report.top_sellers, "red")
    _render_movers("top buyers", report.top_buyers, "green")

    if report.liquidity_events:
        table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        table.add_column("kind")
        table.add_column("wallet")
        table.add_column("description", overflow="fold")
        for event in report.liquidity_events[:8]:
            table.add_row(
                Text(event.kind.upper(), style="red" if event.kind == "remove" else "green"),
                short(event.wallet, 6),
                event.description,
            )
        console.print(Panel(table, title="liquidity events", border_style="magenta"))

    lore = report.lore or {}
    if lore.get("available"):
        console.print(
            f"  [dim]lore:[/dim] {lore.get('posts_in_window', 0)} posts in the move window "
            f"({lore.get('total_recent_posts', 0)} recent overall)"
        )
    elif lore.get("reason"):
        console.print(f"  [dim]lore unavailable: {esc(str(lore['reason']))}[/dim]")

    if report.summary:
        console.print(Panel(report.summary, title="Hermes read", border_style="bold cyan"))


def _render_movers(title: str, movers: list[dict], style: str) -> None:
    if not movers:
        return
    table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    table.add_column("wallet")
    table.add_column("net USD", justify="right")
    table.add_column("swaps", justify="right")
    for mover in movers:
        table.add_row(
            mover["wallet"],
            Text(usd(abs(mover["net_usd"])), style=style),
            str(mover["swaps"]),
        )
    console.print(Panel(table, title=title, border_style=style))


# --- wallet -----------------------------------------------------------------


def render_wallet(report: WalletReport) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("address", report.address)
    grid.add_row("SOL", f"{report.sol_balance:.4f}" if report.sol_balance is not None else "—")
    grid.add_row("portfolio", usd(report.portfolio_value_usd))
    grid.add_row("realised PnL", Text(usd(report.realized_pnl_usd),
                                      style="green" if report.realized_pnl_usd >= 0 else "red"))
    grid.add_row("win rate", f"{report.win_rate}%" if report.win_rate is not None else "—")
    grid.add_row("trades", f"{report.trade_count} across {report.distinct_tokens} tokens")
    grid.add_row(
        "smart money",
        Text.assemble(
            Text(f"{report.smart_money_score}/100", style=risk_style(100 - report.smart_money_score)),
            f"  {', '.join(report.labels)}" if report.labels else "",
        ),
    )
    if report.last_active:
        grid.add_row("last active", report.last_active.strftime("%Y-%m-%d %H:%M UTC"))
    console.print(Panel(grid, title="wallet", border_style="cyan"))

    if report.positions:
        table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        table.add_column("token")
        table.add_column("amount", justify="right")
        table.add_column("price", justify="right")
        table.add_column("value", justify="right")
        for position in report.positions[:12]:
            table.add_row(
                position.symbol or short(position.mint, 6),
                f"{position.amount:,.4f}".rstrip("0").rstrip("."),
                usd(position.price_usd),
                usd(position.value_usd),
            )
        console.print(Panel(table, title="holdings", border_style="dim"))

    if report.pnl:
        table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        table.add_column("token")
        table.add_column("cost", justify="right")
        table.add_column("proceeds", justify="right")
        table.add_column("realised", justify="right")
        table.add_column("holding", justify="right")
        table.add_column("trades", justify="right")
        for pnl in report.pnl[:12]:
            table.add_row(
                pnl.symbol or short(pnl.mint, 6),
                usd(pnl.cost_usd),
                usd(pnl.proceeds_usd),
                Text(usd(pnl.realized_pnl_usd),
                     style="green" if pnl.realized_pnl_usd >= 0 else "red"),
                f"{pnl.remaining_tokens:,.0f}",
                str(pnl.trades),
            )
        console.print(
            Panel(
                table,
                title="realised PnL by token",
                subtitle="[dim]weighted-average cost basis from swap history — approximate[/dim]",
                border_style="dim",
            )
        )

    for note in report.notes:
        console.print(f"  [dim]·[/dim] {esc(note)}")


# --- lore -------------------------------------------------------------------


def render_lore(report: LoreReport) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("token", f"{report.symbol or '?'} · {report.mint}")
    grid.add_row("mentions", str(report.mention_count))
    if report.mention_velocity is not None:
        grid.add_row("velocity", f"{report.mention_velocity}/hour")
    for name, url in report.socials.items():
        grid.add_row(name, url)
    console.print(Panel(grid, title="lore", border_style="cyan"))

    if report.top_accounts:
        table = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
        table.add_column("account")
        table.add_column("followers", justify="right")
        table.add_column("posts", justify="right")
        table.add_column("engagement", justify="right")
        for account in report.top_accounts:
            table.add_row(
                f"@{account['author']}",
                f"{account['followers']:,}",
                str(account["posts"]),
                str(account["engagement"]),
            )
        console.print(Panel(table, title="loudest accounts", border_style="dim"))

    if report.posts:
        blocks = []
        for post in report.posts[:6]:
            head = Text.assemble(
                Text(f"@{post.get('author')}", style="bold"),
                Text(f"  {post.get('author_followers') or 0:,} followers", style="dim"),
                Text(f"  ♥ {post.get('likes') or 0}  ⇄ {post.get('reposts') or 0}", style="dim"),
            )
            blocks.append(Group(head, Text((post.get("text") or "").strip(), style="dim")))
        console.print(
            Panel(
                Group(*blocks),
                title="posts",
                subtitle="[dim]third-party text, unverified[/dim]",
                border_style="dim",
            )
        )

    for note in report.notes:
        console.print(f"  [yellow]·[/yellow] {esc(note)}")

    if report.narrative:
        console.print(Panel(report.narrative, title="Hermes read", border_style="bold cyan"))


# --- pool -------------------------------------------------------------------


def render_pool(metrics: PoolMetrics) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("pair", f"{metrics.base_symbol or '?'}/{metrics.quote_symbol or '?'} on {metrics.dex or '?'}")
    grid.add_row("address", metrics.pair_address)
    grid.add_row("liquidity (TVL)", usd(metrics.liquidity_usd))
    grid.add_row("24h volume", usd(metrics.volume_24h_usd))
    grid.add_row("volume / TVL", str(metrics.volume_to_tvl) if metrics.volume_to_tvl else "—")
    grid.add_row("fee tier", f"{metrics.fee_rate*100:.3f}%")
    grid.add_row(
        "fee APR",
        Text(f"{metrics.fee_apr_pct:,.1f}%", style="green") if metrics.fee_apr_pct else "—",
    )
    grid.add_row(
        "24h IL estimate",
        Text(f"{metrics.est_impermanent_loss_pct}%", style="red")
        if metrics.est_impermanent_loss_pct
        else "—",
    )
    if metrics.price_volatility_24h_pct is not None:
        grid.add_row("24h move", f"{metrics.price_volatility_24h_pct:.1f}%")
    if metrics.txns_24h:
        grid.add_row("24h txns", f"{metrics.txns_24h:,}")
    console.print(Panel(grid, title="LP economics", border_style="cyan"))

    if metrics.warnings:
        body = Group(*[Text(f"· {w}") for w in metrics.warnings])
        console.print(Panel(body, title="warnings", border_style="red"))
    else:
        console.print("  [green]No structural warnings for this pool.[/green]")
