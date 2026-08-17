"""Liquidity-provider view of a pool.

Answers the question an LP actually has: does the fee income on this pool
compensate for the impermanent loss and the exit risk? Fee APR alone is a
marketing number — it means nothing next to a token that halved.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ..context import Hermes
from ..http import SourceError
from ..models import PoolMetrics

log = logging.getLogger("hermes.lp")

# Typical taker fee by DEX. Concentrated-liquidity pools have per-pool tiers, so
# these are defaults — override with --fee when you know the actual tier.
DEX_FEE_RATES: dict[str, float] = {
    "raydium": 0.0025,
    "orca": 0.003,
    "meteora": 0.003,
    "pumpswap": 0.0025,
    "lifinity": 0.002,
    "phoenix": 0.0002,
    "whirlpool": 0.003,
}
DEFAULT_FEE_RATE = 0.0025


def impermanent_loss_pct(price_ratio: float) -> float:
    """IL for a 50/50 constant-product position after a price ratio move.

    price_ratio = new_price / entry_price. Returns a negative percentage.
    """
    if price_ratio <= 0:
        return 0.0
    il = 2 * math.sqrt(price_ratio) / (1 + price_ratio) - 1
    return round(il * 100, 3)


def fee_apr_pct(volume_24h_usd: float, liquidity_usd: float, fee_rate: float) -> float | None:
    """Annualised fee yield assuming today's volume repeats and your share of
    the pool stays constant. Both assumptions are optimistic."""
    if liquidity_usd <= 0:
        return None
    daily_fees = volume_24h_usd * fee_rate
    return round(daily_fees / liquidity_usd * 365 * 100, 2)


async def analyse_pool(
    hermes: Hermes, mint_or_pair: str, *, fee_rate: float | None = None
) -> PoolMetrics:
    pair = await _resolve_pair(hermes, mint_or_pair)

    dex = pair.get("dexId")
    liquidity = _f((pair.get("liquidity") or {}).get("usd")) or 0.0
    volume_24h = _f((pair.get("volume") or {}).get("h24")) or 0.0
    change_24h = _f((pair.get("priceChange") or {}).get("h24"))
    txns = pair.get("txns") or {}
    txns_24h = None
    if isinstance(txns.get("h24"), dict):
        txns_24h = (txns["h24"].get("buys") or 0) + (txns["h24"].get("sells") or 0)

    rate = fee_rate if fee_rate is not None else DEX_FEE_RATES.get(dex or "", DEFAULT_FEE_RATE)
    apr = fee_apr_pct(volume_24h, liquidity, rate)

    il = None
    if change_24h is not None:
        il = impermanent_loss_pct(1 + change_24h / 100)

    metrics = PoolMetrics(
        pair_address=pair.get("pairAddress", ""),
        dex=dex,
        base_symbol=(pair.get("baseToken") or {}).get("symbol"),
        quote_symbol=(pair.get("quoteToken") or {}).get("symbol"),
        liquidity_usd=liquidity or None,
        volume_24h_usd=volume_24h or None,
        fee_rate=rate,
        fee_apr_pct=apr,
        volume_to_tvl=round(volume_24h / liquidity, 3) if liquidity else None,
        price_volatility_24h_pct=abs(change_24h) if change_24h is not None else None,
        est_impermanent_loss_pct=il,
        txns_24h=txns_24h,
    )
    metrics.warnings = _warnings(metrics, hermes.config.thresholds.min_liquidity_usd)

    # Exit test: what a real $1k withdrawal actually costs to unwind.
    base_mint = (pair.get("baseToken") or {}).get("address")
    if base_mint:
        try:
            depth = await hermes.jupiter.depth_check(base_mint, usd_size=1_000.0)
            if (depth.get("slippage_pct") or 0) > 5:
                metrics.warnings.append(
                    f"Exiting $1,000 of {metrics.base_symbol} costs "
                    f"{depth['slippage_pct']}% slippage."
                )
        except SourceError as exc:
            log.debug("depth check failed: %s", exc)

    return metrics


async def _resolve_pair(hermes: Hermes, mint_or_pair: str) -> dict[str, Any]:
    """Accept either a pair address or a token mint/ticker."""
    try:
        return await hermes.dex.pair(mint_or_pair)
    except SourceError:
        pass
    meta = await hermes.dex.resolve(mint_or_pair)
    if not meta.pair_address:
        raise SourceError("dexscreener", f"no pool found for {mint_or_pair}")
    return await hermes.dex.pair(meta.pair_address)


def _warnings(metrics: PoolMetrics, min_liquidity: float) -> list[str]:
    warnings: list[str] = []
    liquidity = metrics.liquidity_usd or 0.0

    if liquidity < min_liquidity:
        warnings.append(
            f"Liquidity is only ${liquidity:,.0f} — your own deposit would move the price."
        )

    if metrics.fee_apr_pct is not None and metrics.est_impermanent_loss_pct is not None:
        # Compare one day of fees against one day of realised divergence.
        daily_fee_pct = metrics.fee_apr_pct / 365
        if abs(metrics.est_impermanent_loss_pct) > daily_fee_pct:
            warnings.append(
                f"Yesterday's impermanent loss ({metrics.est_impermanent_loss_pct}%) "
                f"exceeded the fees earned ({daily_fee_pct:.3f}%) — the pool paid you "
                "less than the price move cost you."
            )

    if metrics.volume_to_tvl is not None and metrics.volume_to_tvl < 0.1:
        warnings.append(
            f"Volume/TVL is {metrics.volume_to_tvl} — capital is sitting idle, "
            "fee income will be thin."
        )

    if metrics.fee_apr_pct is not None and metrics.fee_apr_pct > 1000:
        warnings.append(
            f"Headline APR of {metrics.fee_apr_pct:,.0f}% comes from a single day of "
            "volume on a small pool. It will not persist — do not size on it."
        )

    if metrics.price_volatility_24h_pct is not None and metrics.price_volatility_24h_pct > 50:
        warnings.append(
            f"Base token moved {metrics.price_volatility_24h_pct:.0f}% in 24h — "
            "IL risk dominates fee income at this volatility."
        )

    return warnings


def _f(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
