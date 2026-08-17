"""GMGN — smart-money labels, wallet win rates, token OHLCV.

Caveat worth stating plainly: GMGN publishes no official API. These are the
endpoints its web app calls, and they sit behind Cloudflare. Expect this source
to fail intermittently (403/503) and design around that — every method here
degrades to an empty result rather than raising, and `available` reports whether
the last call actually worked.

Everything Hermes concludes is also derivable from Helius + RPC; GMGN is a
convenience layer, never the sole basis for a verdict.
"""

from __future__ import annotations

import logging
from typing import Any

from ..http import HttpClient, SourceError
from ..models import Candle

log = logging.getLogger("hermes.gmgn")

SOURCE = "gmgn"
BASE = "https://gmgn.ai/defi/quotation/v1"

HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://gmgn.ai/",
    "Origin": "https://gmgn.ai",
}

RESOLUTION_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


class GMGN:
    def __init__(self, http: HttpClient, *, enabled: bool = True):
        self.http = http
        self.enabled = enabled
        self.last_error: str | None = None

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if not self.enabled:
            self.last_error = "gmgn disabled in config"
            return None
        try:
            data = await self.http.get_json(
                f"{BASE}{path}", source=SOURCE, params=params, headers=HEADERS, cache_ttl=60
            )
        except SourceError as exc:
            # Cloudflare challenges show up as 403/503 with an HTML body.
            self.last_error = str(exc)
            log.debug("gmgn unavailable: %s", exc)
            return None
        self.last_error = None
        if isinstance(data, dict) and data.get("code") not in (0, None):
            self.last_error = data.get("msg") or f"gmgn error code {data.get('code')}"
            return None
        return (data or {}).get("data") if isinstance(data, dict) else data

    async def token_info(self, mint: str) -> dict[str, Any]:
        """Token stats including holder count, top-10 share, and rug indicators."""
        data = await self._get(f"/tokens/sol/{mint}")
        if not data:
            return {}
        token = data.get("token") if isinstance(data, dict) else None
        return token or data

    async def wallet_stats(self, wallet: str, period: str = "7d") -> dict[str, Any]:
        """Realised PnL, win rate and trade counts as GMGN computes them."""
        data = await self._get(f"/smartmoney/sol/walletNew/{wallet}", {"period": period})
        return data or {}

    async def top_traders(self, mint: str) -> list[dict[str, Any]]:
        """Wallets with the largest realised PnL on this token."""
        data = await self._get(f"/tokens/top_traders/sol/{mint}")
        if isinstance(data, list):
            return data
        return (data or {}).get("list") or []

    async def holders(self, mint: str, limit: int = 50) -> list[dict[str, Any]]:
        data = await self._get(f"/tokens/top_holders/sol/{mint}", {"limit": limit})
        if isinstance(data, list):
            return data
        return (data or {}).get("list") or []

    async def candles(
        self, mint: str, *, resolution: str = "5m", limit: int = 200
    ) -> list[Candle]:
        """OHLCV bars. Returns [] when GMGN is unreachable — callers must handle that."""
        if resolution not in RESOLUTION_SECONDS:
            raise ValueError(f"unsupported resolution: {resolution}")
        data = await self._get(
            f"/tokens/kline/sol/{mint}", {"resolution": resolution, "limit": limit}
        )
        rows = data if isinstance(data, list) else (data or {}).get("list") or []
        candles: list[Candle] = []
        for row in rows:
            try:
                ts = int(row.get("time") or row.get("timestamp") or 0)
                if ts > 10**12:  # milliseconds
                    ts //= 1000
                candles.append(
                    Candle(
                        ts=ts,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume") or 0.0),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        candles.sort(key=lambda c: c.ts)
        return candles
