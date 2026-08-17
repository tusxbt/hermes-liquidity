"""Telegram delivery for watch-daemon alerts."""

from __future__ import annotations

import html
import logging

from ..config import Config
from ..http import HttpClient, SourceError

log = logging.getLogger("hermes.telegram")

SOURCE = "telegram"
API = "https://api.telegram.org"
MAX_MESSAGE_CHARS = 4_000


class Telegram:
    def __init__(self, http: HttpClient, config: Config):
        self.http = http
        self.token = config.telegram_bot_token
        self.chat_id = config.telegram_chat_id

    @property
    def available(self) -> bool:
        return bool(self.token and self.chat_id)

    async def send(self, text: str, *, disable_preview: bool = True) -> bool:
        """Send a message. Returns False on failure rather than raising — a
        broken alert channel must not take down the watch loop."""
        if not self.available:
            log.debug("telegram not configured, skipping send")
            return False

        try:
            await self.http.post_json(
                f"{API}/bot{self.token}/sendMessage",
                source=SOURCE,
                json_body={
                    "chat_id": self.chat_id,
                    "text": text[:MAX_MESSAGE_CHARS],
                    "parse_mode": "HTML",
                    "disable_web_page_preview": disable_preview,
                },
                cache=False,
            )
            return True
        except SourceError as exc:
            log.error("telegram send failed: %s", exc)
            return False


def escape(text: str) -> str:
    """Escape user/third-party text before putting it in an HTML-parsed message."""
    return html.escape(str(text), quote=False)
