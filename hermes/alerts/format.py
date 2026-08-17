"""Alert message composition, shared by Telegram and console output."""

from __future__ import annotations

from ..models import (
    Anomaly,
    CausalReport,
    Direction,
    Severity,
    TokenMeta,
    WalletReport,
)
from .telegram import escape

SEVERITY_MARK = {
    Severity.LOW: "·",
    Severity.MEDIUM: "!",
    Severity.HIGH: "!!",
    Severity.CRITICAL: "!!!",
}


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1_000_000:
        return f"${value/1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value/1_000:,.1f}k"
    if abs(value) >= 1:
        return f"${value:,.2f}"
    return f"${value:.8f}".rstrip("0")


def _short(address: str, keep: int = 4) -> str:
    return f"{address[:keep]}…{address[-keep:]}" if len(address) > keep * 2 + 1 else address


def anomaly_alert(
    meta: TokenMeta,
    report: CausalReport,
    *,
    narrative: str | None = None,
) -> str:
    """Compose the Telegram body for a detected pump/dump."""
    anomaly = report.anomaly
    symbol = escape(meta.symbol or _short(meta.mint))
    lines: list[str] = []

    if anomaly:
        arrow = "▲" if anomaly.direction == Direction.PUMP else "▼"
        mark = SEVERITY_MARK[anomaly.severity]
        lines.append(
            f"<b>{mark} {symbol} {arrow} {anomaly.pct_change:+.1f}%</b> "
            f"over {anomaly.window_minutes:.0f}m"
        )
        lines.append(
            f"{_usd(anomaly.price_start)} → {_usd(anomaly.price_end)} · "
            f"vol {anomaly.volume_ratio:.1f}× normal · z={anomaly.zscore:.1f}"
        )
    else:
        lines.append(f"<b>{symbol}</b> — no clear anomaly window detected")

    lines.append(
        f"Liquidity {_usd(meta.liquidity_usd)} · 24h vol {_usd(meta.volume_24h_usd)}"
    )

    if narrative:
        lines.append("")
        lines.append(escape(narrative))
    else:
        lines.append("")
        lines.append("<b>Likely cause</b>")
        for hypothesis in report.hypotheses[:3]:
            lines.append(
                f"• {escape(hypothesis.label)} "
                f"({hypothesis.confidence*100:.0f}% confidence)"
            )
            for item in hypothesis.evidence[:2]:
                lines.append(f"   – {escape(item)}")

    movers = report.top_sellers if (anomaly and anomaly.direction == Direction.DUMP) else report.top_buyers
    if movers:
        label = "Top sellers" if (anomaly and anomaly.direction == Direction.DUMP) else "Top buyers"
        lines.append("")
        lines.append(f"<b>{label}</b>")
        for mover in movers[:3]:
            lines.append(
                f"• <code>{escape(mover['wallet'])}</code> "
                f"{_usd(abs(mover['net_usd']))} in {mover['swaps']} swaps"
            )

    lines.append("")
    lines.append(f"<a href=\"https://dexscreener.com/solana/{meta.mint}\">chart</a> · "
                 f"<code>{escape(meta.mint)}</code>")
    return "\n".join(lines)


def wallet_alert(report: WalletReport, new_swaps: list[dict]) -> str:
    """Compose the body for tracked-wallet activity."""
    lines = [f"<b>Wallet activity</b> <code>{escape(_short(report.address, 6))}</code>"]
    if report.smart_money_score:
        labels = ", ".join(report.labels[:2])
        lines.append(f"Score {report.smart_money_score}/100{f' · {escape(labels)}' if labels else ''}")

    for swap in new_swaps[:6]:
        side = "BUY " if swap.get("direction") == "buy" else "SELL"
        symbol = escape(swap.get("symbol") or _short(swap.get("token_mint", ""), 4))
        lines.append(f"• {side} {symbol} — {_usd(swap.get('usd_value'))}")

    if len(new_swaps) > 6:
        lines.append(f"…and {len(new_swaps) - 6} more")
    return "\n".join(lines)


def anomaly_fingerprint(mint: str, anomaly: Anomaly | None) -> str:
    """Stable identity for an alert so the same move isn't sent twice.

    Bucketed to 15 minutes: a move that keeps extending re-alerts, but the same
    detection across consecutive polls does not.
    """
    if anomaly is None:
        return f"{mint}:none"
    bucket = anomaly.end_ts // 900
    return f"{mint}:{anomaly.direction.value}:{bucket}:{int(abs(anomaly.pct_change) // 10)}"
