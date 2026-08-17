"""Runtime context: one object holding the HTTP client, every data source and
the local database. Analysis functions and agent tools both take this.
"""

from __future__ import annotations

from types import TracebackType

from .config import Config
from .http import HttpClient
from .sources import DexScreener, GMGN, Helius, Jupiter, SolanaRpc, XSearch
from .storage import Storage


class Hermes:
    def __init__(self, config: Config):
        self.config = config
        self.http = HttpClient(
            timeout=config.http_timeout, cache_ttl=config.cache_ttl_seconds
        )
        self.dex = DexScreener(self.http)
        self.jupiter = Jupiter(self.http)
        self.rpc = SolanaRpc(self.http, config.helius_rpc_url)
        self.helius = Helius(self.http, config.helius_api_key)
        self.gmgn = GMGN(self.http, enabled=config.enable_gmgn)
        self.x = XSearch(self.http, config.x_bearer_token)
        self.db = Storage(config.db_path)

    async def aclose(self) -> None:
        await self.http.aclose()
        self.db.close()

    async def __aenter__(self) -> "Hermes":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def agent_available(self) -> tuple[bool, str]:
        """Whether the configured model backend can be constructed.

        For a self-hosted Hermes endpoint this only confirms the configuration is
        coherent — it cannot know the server is actually up until a call is made.
        """
        backend = (self.config.agent.backend or "hermes").lower()
        if backend == "hermes":
            settings = self.config.agent.hermes
            if not settings.base_url:
                return False, "agent.hermes.base_url is empty"
            return True, f"{settings.model} at {settings.base_url}"
        if backend == "claude":
            if not self.config.anthropic_api_key:
                return False, "ANTHROPIC_API_KEY"
            return True, self.config.agent.claude.model
        return False, f"unknown backend {backend!r}"

    def capabilities(self) -> dict[str, bool]:
        """Which analyses are fully available with the current configuration."""
        agent_ok, _ = self.agent_available()
        return {
            "prices_and_pairs": True,
            "onchain_state": True,
            "swap_forensics": self.helius.available,
            "smart_money": self.config.enable_gmgn,
            "lore": self.x.available,
            "agent": agent_ok,
            "telegram_alerts": not self.config.missing_for("telegram"),
        }
