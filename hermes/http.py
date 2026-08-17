"""Shared async HTTP client: retries, per-host rate limiting, short-lived caching.

Every data source in `hermes.sources` goes through this so that free-tier rate
limits are respected and repeated calls inside one analysis run are cheap.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

log = logging.getLogger("hermes.http")

RETRY_STATUS = {408, 429, 500, 502, 503, 504}

# Requests per second we allow ourselves per host. Free public endpoints are
# stingy; being a good citizen here avoids getting IP-banned mid-analysis.
HOST_RATE_LIMITS: dict[str, float] = {
    "api.mainnet-beta.solana.com": 4.0,
    "api.dexscreener.com": 4.0,
    "lite-api.jup.ag": 5.0,
    "gmgn.ai": 1.0,
    "api.x.com": 1.0,
}
DEFAULT_RATE_LIMIT = 10.0

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


class SourceError(RuntimeError):
    """A data source failed in a way the caller should surface, not crash on."""

    def __init__(self, source: str, message: str, *, status: int | None = None):
        self.source = source
        self.status = status
        super().__init__(f"[{source}] {message}")


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class _RateLimiter:
    """Simple per-host spacing: never issue two requests closer than 1/rps."""

    def __init__(self) -> None:
        self._next_allowed: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, host: str) -> None:
        lock = self._locks.setdefault(host, asyncio.Lock())
        min_gap = 1.0 / HOST_RATE_LIMITS.get(host, DEFAULT_RATE_LIMIT)
        async with lock:
            now = time.monotonic()
            wait = self._next_allowed.get(host, 0.0) - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_allowed[host] = now + min_gap


class HttpClient:
    """Thin wrapper over httpx.AsyncClient used by all sources."""

    def __init__(self, *, timeout: float = 30.0, cache_ttl: int = 30, max_retries: int = 3):
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
        )
        self._cache: dict[str, _CacheEntry] = {}
        self._cache_ttl = cache_ttl
        self._max_retries = max_retries
        self._limiter = _RateLimiter()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "HttpClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _cache_key(self, method: str, url: str, params: Any, body: Any) -> str:
        return "|".join(
            [
                method,
                url,
                json.dumps(params, sort_keys=True, default=str) if params else "",
                json.dumps(body, sort_keys=True, default=str) if body else "",
            ]
        )

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        source: str,
        params: dict[str, Any] | None = None,
        json_body: Any | None = None,
        headers: dict[str, str] | None = None,
        cache: bool = True,
        cache_ttl: int | None = None,
    ) -> Any:
        key = self._cache_key(method, url, params, json_body)
        if cache:
            entry = self._cache.get(key)
            if entry and entry.expires_at > time.monotonic():
                return entry.value

        host = urlsplit(url).hostname or url
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            await self._limiter.acquire(host)
            try:
                response = await self._client.request(
                    method, url, params=params, json=json_body, headers=headers
                )
            except httpx.HTTPError as exc:  # network-level failure
                last_error = exc
                if attempt == self._max_retries:
                    raise SourceError(source, f"network error: {exc}") from exc
                await self._backoff(attempt)
                continue

            if response.status_code in RETRY_STATUS and attempt < self._max_retries:
                retry_after = response.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else None
                log.debug("%s -> %s, retrying", url, response.status_code)
                await self._backoff(attempt, override=delay)
                continue

            if response.status_code >= 400:
                raise SourceError(
                    source,
                    f"HTTP {response.status_code}: {response.text[:200]}",
                    status=response.status_code,
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise SourceError(source, f"response was not JSON: {response.text[:200]}") from exc

            if cache:
                ttl = self._cache_ttl if cache_ttl is None else cache_ttl
                self._cache[key] = _CacheEntry(data, time.monotonic() + ttl)
            return data

        raise SourceError(source, f"exhausted retries: {last_error}")

    async def get_json(self, url: str, **kwargs: Any) -> Any:
        return await self.request_json("GET", url, **kwargs)

    async def post_json(self, url: str, **kwargs: Any) -> Any:
        return await self.request_json("POST", url, **kwargs)

    @staticmethod
    async def _backoff(attempt: int, *, override: float | None = None) -> None:
        delay = override if override is not None else (2**attempt) * 0.5
        await asyncio.sleep(delay + random.uniform(0, 0.3))
