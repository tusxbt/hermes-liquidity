"""Why did it pump? Why did it dump?

The approach: locate the move, pull every swap and liquidity event in a window
around it, aggregate net flow per wallet, then test a fixed set of hypotheses
against that evidence. Each hypothesis carries the transactions that support it,
so the answer is auditable rather than a vibe.

Heuristics produce the ranked hypotheses; the agent layer turns them into prose.
Deliberately kept separate so the forensics still work without an API key.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Any

from ..context import Hermes
from ..http import SourceError
from ..models import (
    Anomaly,
    CausalReport,
    CauseHypothesis,
    Direction,
    LiquidityEvent,
    SOL_MINT,
    Swap,
    TokenMeta,
)
from .anomaly import candles_from_snapshots, detect_anomalies

log = logging.getLogger("hermes.causality")

# How far either side of the move to look for causes. Sells that set up a dump
# often land just before the candle that registers it.
LEAD_SECONDS = 900
TRAIL_SECONDS = 300


async def explain_move(
    hermes: Hermes,
    mint_or_symbol: str,
    *,
    hours: int = 6,
    anomaly: Anomaly | None = None,
) -> CausalReport:
    meta = await hermes.dex.resolve(mint_or_symbol)
    mint = meta.mint

    if anomaly is None:
        anomaly = await _find_recent_anomaly(hermes, mint, hours=hours)

    if anomaly is not None:
        window_start = anomaly.start_ts - LEAD_SECONDS
        window_end = anomaly.end_ts + TRAIL_SECONDS
    else:
        window_end = int(time.time())
        window_start = window_end - hours * 3600

    report = CausalReport(mint=mint, anomaly=anomaly)

    swaps, liquidity_events = await _collect_onchain(hermes, meta, window_start, window_end)
    report.liquidity_events = liquidity_events

    sol_price = await hermes.jupiter.sol_price() or 0.0
    _price_swaps(swaps, meta, sol_price)

    flows = _net_flows(swaps)
    report.net_flows = {w: round(v, 2) for w, v in flows.items()}
    report.top_buyers = _rank(flows, swaps, positive=True)
    report.top_sellers = _rank(flows, swaps, positive=False)

    report.lore = await _collect_lore(hermes, meta, window_start, window_end)

    report.hypotheses = build_hypotheses(
        meta=meta,
        anomaly=anomaly,
        swaps=swaps,
        liquidity_events=liquidity_events,
        top_buyers=report.top_buyers,
        top_sellers=report.top_sellers,
        lore=report.lore,
        whale_pct_threshold=hermes.config.thresholds.whale_flow_pct_of_liquidity,
    )
    return report


async def _find_recent_anomaly(hermes: Hermes, mint: str, *, hours: int) -> Anomaly | None:
    """Try GMGN candles first; fall back to our own recorded snapshots."""
    thresholds = hermes.config.thresholds
    candles = await hermes.gmgn.candles(mint, resolution="5m", limit=min(500, hours * 12 + 60))
    if not candles:
        since = int(time.time()) - hours * 3600
        candles = candles_from_snapshots(hermes.db.price_history(mint, since_ts=since))
    if not candles:
        return None

    cutoff = int(time.time()) - hours * 3600
    found = [a for a in detect_anomalies(candles, thresholds) if a.end_ts >= cutoff]
    return found[-1] if found else None


async def _collect_onchain(
    hermes: Hermes, meta: TokenMeta, start_ts: int, end_ts: int
) -> tuple[list[Swap], list[LiquidityEvent]]:
    """Pull swaps and LP events for the pool over the window."""
    if not hermes.helius.available or not meta.pair_address:
        return [], []

    try:
        transactions = await hermes.helius.transactions_since(
            meta.pair_address, start_ts, max_pages=5
        )
    except SourceError as exc:
        log.warning("helius fetch failed: %s", exc)
        return [], []

    in_window = [tx for tx in transactions if start_ts <= int(tx.get("timestamp") or 0) <= end_ts]
    swaps = hermes.helius.parse_swaps(in_window, meta.mint)
    liquidity = hermes.helius.parse_liquidity_events(in_window)
    return swaps, liquidity


def _price_swaps(swaps: list[Swap], meta: TokenMeta, sol_price: float) -> None:
    """Attach a USD value to each swap, in place."""
    token_price = meta.price_usd or 0.0
    for swap in swaps:
        if swap.quote_mint == SOL_MINT and sol_price:
            swap.usd_value = swap.quote_amount * sol_price
        elif swap.quote_amount:
            swap.usd_value = swap.quote_amount  # already a stable
        elif token_price:
            swap.usd_value = swap.token_amount * token_price


def _net_flows(swaps: list[Swap]) -> dict[str, float]:
    """Net USD per wallet. Positive = net buyer, negative = net seller."""
    flows: dict[str, float] = defaultdict(float)
    for swap in swaps:
        if not swap.wallet or swap.usd_value is None:
            continue
        flows[swap.wallet] += swap.usd_value if swap.direction == "buy" else -swap.usd_value
    return dict(flows)


def _rank(
    flows: dict[str, float], swaps: list[Swap], *, positive: bool, limit: int = 5
) -> list[dict[str, Any]]:
    counts: dict[str, int] = defaultdict(int)
    for swap in swaps:
        counts[swap.wallet] += 1

    selected = [(w, v) for w, v in flows.items() if (v > 0) == positive and v != 0]
    selected.sort(key=lambda kv: kv[1], reverse=positive)
    return [
        {"wallet": wallet, "net_usd": round(value, 2), "swaps": counts.get(wallet, 0)}
        for wallet, value in selected[:limit]
    ]


async def _collect_lore(
    hermes: Hermes, meta: TokenMeta, start_ts: int, end_ts: int
) -> dict[str, Any]:
    if not hermes.x.available:
        return {"available": False, "reason": "X_BEARER_TOKEN not set"}
    hours = max(1, int((int(time.time()) - start_ts) / 3600) + 1)
    try:
        result = await hermes.x.search_token(meta.symbol, meta.mint, hours=min(hours, 168))
    except SourceError as exc:
        return {"available": False, "reason": str(exc)}

    in_window = [
        p
        for p in result["posts"]
        if _iso_to_ts(p.get("created_at")) and start_ts <= _iso_to_ts(p["created_at"]) <= end_ts
    ]
    return {
        "available": True,
        "total_recent_posts": result["count"],
        "posts_in_window": len(in_window),
        "top_posts": in_window[:5] or result["posts"][:5],
    }


def _iso_to_ts(value: str | None) -> int | None:
    if not value:
        return None
    from datetime import datetime

    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def build_hypotheses(
    *,
    meta: TokenMeta,
    anomaly: Anomaly | None,
    swaps: list[Swap],
    liquidity_events: list[LiquidityEvent],
    top_buyers: list[dict[str, Any]],
    top_sellers: list[dict[str, Any]],
    lore: dict[str, Any],
    whale_pct_threshold: float,
) -> list[CauseHypothesis]:
    """Score each candidate cause against the collected evidence.

    Pure function so the ranking logic is testable without any network calls.
    """
    hypotheses: list[CauseHypothesis] = []
    liquidity = meta.liquidity_usd or 0.0
    direction = anomaly.direction if anomaly else None

    # 1. Liquidity pulled — the highest-conviction dump explanation there is.
    removals = [e for e in liquidity_events if e.kind == "remove"]
    if removals:
        hypotheses.append(
            CauseHypothesis(
                label="Liquidity removed from the pool",
                confidence=0.9,
                evidence=[f"{e.description} (tx {e.signature[:16]}…)" for e in removals[:3]],
                actors=[e.wallet for e in removals if e.wallet][:3],
            )
        )

    additions = [e for e in liquidity_events if e.kind == "add"]
    if additions and direction == Direction.PUMP:
        hypotheses.append(
            CauseHypothesis(
                label="Liquidity added, deepening the pool",
                confidence=0.5,
                evidence=[f"{e.description} (tx {e.signature[:16]}…)" for e in additions[:3]],
                actors=[e.wallet for e in additions if e.wallet][:3],
            )
        )

    # 2. One wallet moved size relative to pool depth.
    ranked = top_sellers if direction == Direction.DUMP else top_buyers
    if ranked and liquidity > 0:
        leader = ranked[0]
        pct_of_liquidity = abs(leader["net_usd"]) / liquidity * 100
        if pct_of_liquidity >= whale_pct_threshold:
            verb = "dumped into" if direction == Direction.DUMP else "bought"
            hypotheses.append(
                CauseHypothesis(
                    label=f"Single wallet {verb} the pool at size",
                    confidence=min(0.9, 0.45 + pct_of_liquidity / 100),
                    evidence=[
                        f"{leader['wallet']} net ${abs(leader['net_usd']):,.0f} "
                        f"({pct_of_liquidity:.1f}% of ${liquidity:,.0f} liquidity) "
                        f"across {leader['swaps']} swaps"
                    ],
                    actors=[leader["wallet"]],
                )
            )

    # 3. Many wallets, none dominant — organic flow rather than one actor.
    if len(ranked) >= 3 and liquidity > 0:
        total = sum(abs(r["net_usd"]) for r in ranked)
        leader_share = abs(ranked[0]["net_usd"]) / total if total else 0
        if leader_share < 0.4 and total / liquidity * 100 > 2:
            hypotheses.append(
                CauseHypothesis(
                    label="Broad participation — flow spread across many wallets",
                    confidence=0.55,
                    evidence=[
                        f"{len(ranked)} wallets moved ${total:,.0f} net; "
                        f"the largest is only {leader_share*100:.0f}% of that"
                    ],
                    actors=[r["wallet"] for r in ranked[:3]],
                )
            )

    # 4. Coordinated entry: many wallets buying in a tight time cluster.
    cluster = _detect_buy_cluster(swaps)
    if cluster and direction == Direction.PUMP:
        hypotheses.append(
            CauseHypothesis(
                label="Coordinated buying (possible bundle or bot cluster)",
                confidence=0.6,
                evidence=[
                    f"{cluster['wallets']} distinct wallets bought within "
                    f"{cluster['span_seconds']}s of each other"
                ],
                actors=cluster["sample"],
            )
        )

    # 5. Narrative-driven — social activity spiked in the same window.
    if lore.get("available") and lore.get("posts_in_window", 0) >= 5:
        top_post = (lore.get("top_posts") or [{}])[0]
        hypotheses.append(
            CauseHypothesis(
                label="Social/narrative catalyst",
                confidence=0.5,
                evidence=[
                    f"{lore['posts_in_window']} posts in the move window",
                    f"top post by @{top_post.get('author')} "
                    f"({top_post.get('likes', 0)} likes): {(top_post.get('text') or '')[:160]}",
                ],
            )
        )

    # 6. Nothing found — say so rather than inventing a story.
    if not hypotheses:
        reason = (
            "no swap data available (Helius key missing or pool has no indexed activity)"
            if not swaps
            else "swaps were present but none crossed a significance threshold"
        )
        hypotheses.append(
            CauseHypothesis(
                label="No dominant cause identified",
                confidence=0.2,
                evidence=[reason],
            )
        )

    hypotheses.sort(key=lambda h: h.confidence, reverse=True)
    return hypotheses


def _detect_buy_cluster(
    swaps: list[Swap], *, window_seconds: int = 60, min_wallets: int = 5
) -> dict[str, Any] | None:
    """Look for many distinct wallets buying inside a short window — the
    signature of a bundle, a sniper set, or a coordinated call."""
    buys = sorted([s for s in swaps if s.direction == "buy"], key=lambda s: s.ts)
    if len(buys) < min_wallets:
        return None

    best: dict[str, Any] | None = None
    left = 0
    for right in range(len(buys)):
        while buys[right].ts - buys[left].ts > window_seconds:
            left += 1
        wallets = {s.wallet for s in buys[left : right + 1] if s.wallet}
        if len(wallets) >= min_wallets and (best is None or len(wallets) > best["wallets"]):
            best = {
                "wallets": len(wallets),
                "span_seconds": buys[right].ts - buys[left].ts,
                "sample": list(wallets)[:5],
            }
    return best
