"""Jupiter — free USD pricing and route-based liquidity depth.

Used to price wallet holdings in bulk (one call for many mints) and to sanity
check how much size a pool can actually absorb.
Docs: https://dev.jup.ag/docs
"""

from __future__ import annotations

from typing import Any, Iterable

from ..http import HttpClient, SourceError
from ..models import SOL_MINT, USDC_MINT

SOURCE = "jupiter"
PRICE_BASE = "https://lite-api.jup.ag/price/v3"
QUOTE_BASE = "https://lite-api.jup.ag/swap/v1/quote"

MAX_IDS_PER_CALL = 50


class Jupiter:
    def __init__(self, http: HttpClient):
        self.http = http

    async def prices(self, mints: Iterable[str]) -> dict[str, float]:
        """USD price per mint. Missing mints are simply absent from the result."""
        unique = [m for m in dict.fromkeys(mints) if m]
        out: dict[str, float] = {}
        for i in range(0, len(unique), MAX_IDS_PER_CALL):
            batch = unique[i : i + MAX_IDS_PER_CALL]
            try:
                data = await self.http.get_json(
                    PRICE_BASE, source=SOURCE, params={"ids": ",".join(batch)}, cache_ttl=20
                )
            except SourceError:
                continue
            for mint, entry in (data or {}).items():
                price = (entry or {}).get("usdPrice")
                if price is not None:
                    out[mint] = float(price)
        return out

    async def price(self, mint: str) -> float | None:
        return (await self.prices([mint])).get(mint)

    async def sol_price(self) -> float | None:
        return await self.price(SOL_MINT)

    async def depth_check(
        self, mint: str, *, usd_size: float = 1_000.0, decimals: int = 9
    ) -> dict[str, Any]:
        """Quote a sell of ~`usd_size` worth of the token and report slippage.

        For an LP this is the honest measure of exit liquidity: a pool can show
        $200k TVL and still cost you 15% to leave.
        """
        price = await self.price(mint)
        if not price or price <= 0:
            raise SourceError(SOURCE, f"no price for {mint}")

        amount = int((usd_size / price) * (10**decimals))
        data = await self.http.get_json(
            QUOTE_BASE,
            source=SOURCE,
            params={
                "inputMint": mint,
                "outputMint": USDC_MINT,
                "amount": amount,
                "slippageBps": 5_000,
            },
            cache_ttl=20,
        )
        out_usd = float(data.get("outAmount", 0)) / 1e6
        price_impact = float(data.get("priceImpactPct") or 0.0) * 100
        return {
            "mint": mint,
            "test_size_usd": usd_size,
            "received_usd": round(out_usd, 2),
            "slippage_pct": round((1 - out_usd / usd_size) * 100, 2) if usd_size else None,
            "price_impact_pct": round(price_impact, 3),
            "routes": len(data.get("routePlan") or []),
        }
