"""DexScreener — free, no key. Price, liquidity, volume, pair discovery, socials.

This is the backbone for "what is this token and where does it trade".
Docs: https://docs.dexscreener.com/api/reference
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..http import HttpClient, SourceError
from ..models import TokenMeta

BASE = "https://api.dexscreener.com"
SOURCE = "dexscreener"


def _f(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _best_pair(pairs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the pair a trader would actually route through: deepest liquidity."""
    solana = [p for p in pairs if p.get("chainId") == "solana"] or pairs
    if not solana:
        return None
    return max(solana, key=lambda p: _f((p.get("liquidity") or {}).get("usd")) or 0.0)


def pair_to_meta(pair: dict[str, Any]) -> TokenMeta:
    base = pair.get("baseToken") or {}
    liq = pair.get("liquidity") or {}
    vol = pair.get("volume") or {}
    change = pair.get("priceChange") or {}
    info = pair.get("info") or {}

    created_at = None
    if pair.get("pairCreatedAt"):
        created_at = datetime.fromtimestamp(pair["pairCreatedAt"] / 1000, tz=timezone.utc)

    socials = {
        s["type"]: s["url"]
        for s in info.get("socials", [])
        if isinstance(s, dict) and s.get("type") and s.get("url")
    }

    return TokenMeta(
        mint=base.get("address", ""),
        symbol=base.get("symbol"),
        name=base.get("name"),
        price_usd=_f(pair.get("priceUsd")),
        market_cap_usd=_f(pair.get("marketCap")),
        fdv_usd=_f(pair.get("fdv")),
        liquidity_usd=_f(liq.get("usd")),
        volume_24h_usd=_f(vol.get("h24")),
        price_change_24h_pct=_f(change.get("h24")),
        price_change_1h_pct=_f(change.get("h1")),
        price_change_5m_pct=_f(change.get("m5")),
        created_at=created_at,
        pair_address=pair.get("pairAddress"),
        dex=pair.get("dexId"),
        socials=socials,
        websites=[w["url"] for w in info.get("websites", []) if isinstance(w, dict) and w.get("url")],
    )


class DexScreener:
    def __init__(self, http: HttpClient):
        self.http = http

    async def pairs_for_token(self, mint: str) -> list[dict[str, Any]]:
        data = await self.http.get_json(
            f"{BASE}/token-pairs/v1/solana/{mint}", source=SOURCE, cache_ttl=30
        )
        if isinstance(data, dict):  # older shape
            data = data.get("pairs") or []
        return data or []

    async def token_meta(self, mint: str) -> TokenMeta:
        pairs = await self.pairs_for_token(mint)
        pair = _best_pair(pairs)
        if not pair:
            raise SourceError(SOURCE, f"no Solana pair found for {mint}")
        return pair_to_meta(pair)

    async def pair(self, pair_address: str) -> dict[str, Any]:
        data = await self.http.get_json(
            f"{BASE}/latest/dex/pairs/solana/{pair_address}", source=SOURCE
        )
        pairs = data.get("pairs") or []
        if not pairs:
            raise SourceError(SOURCE, f"pair not found: {pair_address}")
        return pairs[0]

    async def search(self, query: str) -> list[dict[str, Any]]:
        data = await self.http.get_json(
            f"{BASE}/latest/dex/search", source=SOURCE, params={"q": query}
        )
        pairs = data.get("pairs") or []
        return [p for p in pairs if p.get("chainId") == "solana"]

    async def resolve(self, query: str) -> TokenMeta:
        """Accept a mint address or a ticker like 'BONK' and return the best match."""
        if len(query) >= 32 and not query.startswith("$"):
            try:
                return await self.token_meta(query)
            except SourceError:
                pass
        results = await self.search(query.lstrip("$"))
        pair = _best_pair(results)
        if not pair:
            raise SourceError(SOURCE, f"could not resolve token: {query}")
        return pair_to_meta(pair)
