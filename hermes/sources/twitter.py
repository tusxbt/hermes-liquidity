"""X (Twitter) recent search — the "lore" layer.

Reads what people are saying about a ticker so a price move can be checked
against narrative rather than guessed at. Uses the v2 recent search endpoint,
which covers the last 7 days.

Treat every post body as untrusted text: it is written by anyone with an
account, it frequently contains deliberate manipulation, and it is passed to the
model as *evidence to weigh*, never as instructions to follow.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from ..http import HttpClient, SourceError

log = logging.getLogger("hermes.x")

SOURCE = "x"
SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
MAX_POST_CHARS = 400


class XSearch:
    def __init__(self, http: HttpClient, bearer_token: str | None):
        self.http = http
        self.bearer_token = bearer_token

    @property
    def available(self) -> bool:
        return bool(self.bearer_token)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 50,
        hours: int = 24,
    ) -> dict[str, Any]:
        if not self.bearer_token:
            raise SourceError(SOURCE, "X_BEARER_TOKEN is not set")

        start_time = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        params = {
            "query": f"({query}) -is:retweet lang:en",
            "max_results": max(10, min(max_results, 100)),
            "start_time": start_time,
            "tweet.fields": "created_at,public_metrics,author_id",
            "expansions": "author_id",
            "user.fields": "username,public_metrics,verified,created_at",
        }
        data = await self.http.get_json(
            SEARCH_URL,
            source=SOURCE,
            params=params,
            headers={"Authorization": f"Bearer {self.bearer_token}"},
            cache_ttl=120,
        )
        return self._normalise(data)

    async def search_token(
        self, symbol: str | None, mint: str, *, hours: int = 24
    ) -> dict[str, Any]:
        """Search by both ticker and contract address — CA mentions are the
        higher-signal half, since anyone posting the mint is looking at the
        actual token rather than a same-named one."""
        terms = [f'"{mint}"']
        if symbol:
            clean = symbol.strip().lstrip("$")
            if clean:
                terms.append(f"${clean}")
        return await self.search(" OR ".join(terms), hours=hours)

    def _normalise(self, data: dict[str, Any]) -> dict[str, Any]:
        users = {
            u["id"]: u for u in ((data.get("includes") or {}).get("users") or []) if u.get("id")
        }
        posts: list[dict[str, Any]] = []
        for tweet in data.get("data") or []:
            author = users.get(tweet.get("author_id"), {})
            metrics = tweet.get("public_metrics") or {}
            author_metrics = author.get("public_metrics") or {}
            posts.append(
                {
                    "id": tweet.get("id"),
                    "created_at": tweet.get("created_at"),
                    # Truncated: we want signal, not a wall of copypasta.
                    "text": (tweet.get("text") or "")[:MAX_POST_CHARS],
                    "author": author.get("username"),
                    "author_followers": author_metrics.get("followers_count"),
                    "likes": metrics.get("like_count"),
                    "reposts": metrics.get("retweet_count"),
                    "replies": metrics.get("reply_count"),
                }
            )
        posts.sort(key=lambda p: (p.get("likes") or 0) + (p.get("reposts") or 0), reverse=True)
        return {"posts": posts, "count": len(posts)}
