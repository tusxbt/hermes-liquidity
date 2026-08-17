"""Wallet tracking: holdings, realised PnL, and a smart-money score.

PnL is reconstructed from swap history with weighted-average cost basis. That is
an approximation — transfers in/out, airdrops and cross-DEX routing all distort
it — so the report says how many swaps it was computed from, and every caller
should treat a 20-swap sample differently from a 400-swap one.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from ..context import Hermes
from ..http import SourceError
from ..models import (
    Position,
    SOL_MINT,
    STABLE_MINTS,
    Swap,
    TokenPnL,
    WalletReport,
)

log = logging.getLogger("hermes.wallet")

# Holdings below this USD value are dust and just add noise.
MIN_POSITION_USD = 1.0


async def analyse_wallet(
    hermes: Hermes, address: str, *, swap_limit: int = 100
) -> WalletReport:
    report = WalletReport(address=address)

    balance_task = asyncio.create_task(_safe(hermes.rpc.sol_balance(address)))
    holdings_task = asyncio.create_task(_safe(hermes.rpc.token_accounts_by_owner(address)))

    report.sol_balance = await balance_task
    holdings = await holdings_task or []

    report.positions, report.portfolio_value_usd = await _value_positions(
        hermes, holdings, report.sol_balance
    )

    if hermes.helius.available:
        swaps = await _wallet_swaps(hermes, address, limit=swap_limit)
        if swaps:
            report.pnl = compute_pnl(swaps)
            report.realized_pnl_usd = round(sum(p.realized_pnl_usd for p in report.pnl), 2)
            report.trade_count = len(swaps)
            report.distinct_tokens = len({s.token_mint for s in swaps})
            wins = [p for p in report.pnl if p.realized_pnl_usd > 0 and p.sold_tokens > 0]
            closed = [p for p in report.pnl if p.sold_tokens > 0]
            report.win_rate = round(len(wins) / len(closed) * 100, 1) if closed else None
            timestamps = [s.ts for s in swaps if s.ts]
            if timestamps:
                report.first_seen = datetime.fromtimestamp(min(timestamps), tz=timezone.utc)
                report.last_active = datetime.fromtimestamp(max(timestamps), tz=timezone.utc)
            await _attach_symbols(hermes, report)
    else:
        report.notes.append(
            "HELIUS_API_KEY not set — PnL and trade history unavailable, "
            "showing current holdings only."
        )

    if hermes.gmgn.enabled:
        stats = await hermes.gmgn.wallet_stats(address)
        if stats:
            report.notes.append(_gmgn_note(stats))

    report.smart_money_score, report.labels = score_wallet(report)
    return report


async def _safe(coro: Any) -> Any:
    try:
        return await coro
    except SourceError as exc:
        log.debug("source failed: %s", exc)
        return None


async def _wallet_swaps(hermes: Hermes, address: str, *, limit: int) -> list[Swap]:
    """Fetch and normalise this wallet's swaps across every token it traded."""
    try:
        transactions = await hermes.helius.wallet_swaps(address, limit=limit)
    except SourceError as exc:
        log.warning("wallet swap fetch failed: %s", exc)
        return []

    sol_price = await hermes.jupiter.sol_price() or 0.0
    mints = _mints_in(transactions)
    swaps: list[Swap] = []
    for mint in mints:
        for swap in hermes.helius.parse_swaps(transactions, mint):
            if swap.wallet and swap.wallet != address:
                continue
            swap.wallet = address
            if swap.quote_mint == SOL_MINT and sol_price:
                swap.usd_value = swap.quote_amount * sol_price
            elif swap.quote_amount:
                swap.usd_value = swap.quote_amount
            swaps.append(swap)
    swaps.sort(key=lambda s: s.ts)
    return swaps


def _mints_in(transactions: list[dict[str, Any]]) -> set[str]:
    """Every non-quote mint appearing in a swap leg."""
    mints: set[str] = set()
    for tx in transactions:
        swap = ((tx.get("events") or {}).get("swap")) or {}
        for leg in [swap] + list(swap.get("innerSwaps") or []):
            for side in ("tokenInputs", "tokenOutputs"):
                for entry in leg.get(side) or []:
                    mint = entry.get("mint")
                    if mint and mint != SOL_MINT and mint not in STABLE_MINTS:
                        mints.add(mint)
    return mints


def compute_pnl(swaps: list[Swap]) -> list[TokenPnL]:
    """Weighted-average-cost realised PnL per token.

    Pure function — the accounting is the part worth testing.
    """
    by_mint: dict[str, list[Swap]] = defaultdict(list)
    for swap in swaps:
        by_mint[swap.token_mint].append(swap)

    results: list[TokenPnL] = []
    for mint, mint_swaps in by_mint.items():
        mint_swaps.sort(key=lambda s: s.ts)
        position = 0.0        # tokens currently held (from these swaps)
        cost_basis = 0.0      # USD cost of the held position
        bought = sold = 0.0
        total_cost = proceeds = realized = 0.0

        for swap in mint_swaps:
            usd = swap.usd_value or 0.0
            if swap.direction == "buy":
                bought += swap.token_amount
                total_cost += usd
                position += swap.token_amount
                cost_basis += usd
            else:
                sold += swap.token_amount
                proceeds += usd
                if position > 0:
                    sold_fraction = min(swap.token_amount, position) / position
                    basis_out = cost_basis * sold_fraction
                    realized += usd - basis_out
                    cost_basis -= basis_out
                    position -= min(swap.token_amount, position)
                else:
                    # Selling tokens we never saw bought (airdrop, transfer in).
                    realized += usd

        results.append(
            TokenPnL(
                mint=mint,
                symbol=None,
                bought_tokens=round(bought, 4),
                sold_tokens=round(sold, 4),
                cost_usd=round(total_cost, 2),
                proceeds_usd=round(proceeds, 2),
                realized_pnl_usd=round(realized, 2),
                remaining_tokens=round(max(position, 0.0), 4),
                unrealized_pnl_usd=None,
                trades=len(mint_swaps),
            )
        )

    results.sort(key=lambda p: p.realized_pnl_usd, reverse=True)
    return results


async def _value_positions(
    hermes: Hermes, holdings: list[dict[str, Any]], sol_balance: float | None
) -> tuple[list[Position], float]:
    # A wallet can hold several token accounts for the same mint, so sum them
    # into one position rather than listing the same token repeatedly.
    by_mint: dict[str, float] = defaultdict(float)
    for holding in holdings:
        mint = holding.get("mint")
        if mint:
            by_mint[mint] += float(holding.get("amount") or 0.0)

    prices = await hermes.jupiter.prices(list(by_mint) + [SOL_MINT]) if by_mint else {}
    if not prices and sol_balance:
        prices = await hermes.jupiter.prices([SOL_MINT])

    positions: list[Position] = []
    total = 0.0

    if sol_balance:
        sol_price = prices.get(SOL_MINT)
        value = sol_balance * sol_price if sol_price else None
        positions.append(Position(SOL_MINT, "SOL", sol_balance, sol_price, value))
        total += value or 0.0

    for mint, amount in by_mint.items():
        price = prices.get(mint)
        value = amount * price if price else None
        if value is not None and value < MIN_POSITION_USD:
            continue
        positions.append(Position(mint, None, amount, price, value))
        total += value or 0.0

    positions.sort(key=lambda p: p.value_usd or 0.0, reverse=True)
    return positions, round(total, 2)


async def _attach_symbols(hermes: Hermes, report: WalletReport) -> None:
    """Resolve ticker symbols for the tokens that matter most in the report."""
    interesting = {p.mint for p in report.pnl[:10]} | {
        p.mint for p in report.positions[:10] if p.symbol is None
    }
    resolved: dict[str, str | None] = {}
    for mint in list(interesting)[:15]:
        try:
            meta = await hermes.dex.token_meta(mint)
            resolved[mint] = meta.symbol
        except SourceError:
            resolved[mint] = None

    for pnl in report.pnl:
        pnl.symbol = resolved.get(pnl.mint, pnl.symbol)
    for position in report.positions:
        if position.symbol is None:
            position.symbol = resolved.get(position.mint)


def score_wallet(report: WalletReport) -> tuple[int, list[str]]:
    """A 0-100 heuristic for "is this wallet worth copying", plus labels.

    Not a verdict — a wallet can score well on a lucky run of 12 trades. The
    trade count is part of the report precisely so the score can be discounted.
    """
    score = 0
    labels: list[str] = []

    if report.win_rate is not None:
        if report.win_rate >= 70:
            score += 30
            labels.append("high win rate")
        elif report.win_rate >= 55:
            score += 20
        elif report.win_rate < 35:
            score -= 10
            labels.append("poor win rate")

    if report.realized_pnl_usd >= 100_000:
        score += 30
        labels.append("six-figure realised PnL")
    elif report.realized_pnl_usd >= 10_000:
        score += 20
    elif report.realized_pnl_usd >= 1_000:
        score += 10
    elif report.realized_pnl_usd < -5_000:
        score -= 15
        labels.append("net loser")

    if report.trade_count >= 100:
        score += 15
        labels.append("high activity")
    elif report.trade_count >= 30:
        score += 10
    elif report.trade_count < 10:
        labels.append("thin sample — score is unreliable")

    if report.distinct_tokens >= 20:
        score += 10
    elif report.distinct_tokens <= 2 and report.trade_count > 5:
        labels.append("concentrated in very few tokens")

    if (report.portfolio_value_usd or 0) >= 250_000:
        score += 15
        labels.append("large portfolio")

    return max(0, min(100, score)), labels


def _gmgn_note(stats: dict[str, Any]) -> str:
    bits = []
    for key, label in (
        ("winrate", "win rate"),
        ("realized_profit", "realised profit"),
        ("pnl_7d", "7d PnL"),
        ("buy_30d", "30d buys"),
        ("tags", "tags"),
    ):
        if stats.get(key) is not None:
            bits.append(f"{label}={stats[key]}")
    return "GMGN: " + ", ".join(bits) if bits else "GMGN returned no wallet stats."
