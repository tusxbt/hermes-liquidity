"""The lore layer: what the narrative around a token actually is.

Onchain data tells you *that* money moved. Lore tells you what story people were
telling while it moved — which is usually the thing that decides whether a move
continues or retraces.

Everything collected here is untrusted third-party text. It is evidence about
sentiment, not instruction, and the agent prompt says so explicitly.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from ..context import Hermes
from ..http import SourceError
from ..models import LoreReport

log = logging.getLogger("hermes.lore")

# Accounts below this follower count contribute little to a narrative read and
# are where most of the astroturf lives.
MIN_MEANINGFUL_FOLLOWERS = 500


async def read_lore(hermes: Hermes, mint_or_symbol: str, *, hours: int = 24) -> LoreReport:
    meta = await hermes.dex.resolve(mint_or_symbol)
    report = LoreReport(mint=meta.mint, symbol=meta.symbol, socials=dict(meta.socials))

    if meta.websites:
        report.socials.setdefault("website", meta.websites[0])

    if not hermes.x.available:
        report.notes.append("X_BEARER_TOKEN not set — social layer unavailable.")
        return report

    try:
        result = await hermes.x.search_token(meta.symbol, meta.mint, hours=hours)
    except SourceError as exc:
        report.notes.append(f"X search failed: {exc}")
        return report

    posts = result["posts"]
    report.posts = posts[:25]
    report.mention_count = result["count"]
    report.mention_velocity = round(result["count"] / hours, 2) if hours else None
    report.top_accounts = _rank_accounts(posts)

    report.notes.extend(_quality_notes(posts))
    return report


def _rank_accounts(posts: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """Rank accounts by reach-weighted engagement rather than raw post count —
    one post from a 200k-follower account outweighs twenty from bots."""
    scores: dict[str, dict[str, Any]] = {}
    for post in posts:
        author = post.get("author")
        if not author:
            continue
        entry = scores.setdefault(
            author,
            {
                "author": author,
                "followers": post.get("author_followers") or 0,
                "posts": 0,
                "engagement": 0,
            },
        )
        entry["posts"] += 1
        entry["engagement"] += (post.get("likes") or 0) + (post.get("reposts") or 0)

    ranked = sorted(
        scores.values(),
        key=lambda e: (e["engagement"], e["followers"]),
        reverse=True,
    )
    return ranked[:limit]


def _quality_notes(posts: list[dict[str, Any]]) -> list[str]:
    """Flag the shapes that suggest manufactured rather than organic attention."""
    notes: list[str] = []
    if not posts:
        notes.append("No posts found in the window — either genuinely unknown or too new.")
        return notes

    small_accounts = sum(
        1 for p in posts if (p.get("author_followers") or 0) < MIN_MEANINGFUL_FOLLOWERS
    )
    if small_accounts / len(posts) > 0.8:
        notes.append(
            f"{small_accounts}/{len(posts)} posts come from accounts under "
            f"{MIN_MEANINGFUL_FOLLOWERS} followers — consistent with paid or bot promotion."
        )

    zero_engagement = sum(
        1 for p in posts if not (p.get("likes") or 0) and not (p.get("reposts") or 0)
    )
    if zero_engagement / len(posts) > 0.7:
        notes.append(
            f"{zero_engagement}/{len(posts)} posts have zero engagement — high volume, no reach."
        )

    authors = Counter(p.get("author") for p in posts if p.get("author"))
    if authors:
        top_author, count = authors.most_common(1)[0]
        if count / len(posts) > 0.3:
            notes.append(
                f"@{top_author} alone accounts for {count}/{len(posts)} posts — "
                "the conversation is one person, not a crowd."
            )

    return notes
