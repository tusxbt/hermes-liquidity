"""The watch daemon: poll the watchlist, detect moves, send alerts.

One pass over every tracked token and wallet per interval. Each token is polled,
its price recorded, and any anomaly run through the causality analysis before an
alert goes out. Alerts are de-duplicated by fingerprint so a move that persists
across several polls is announced once.

Failures are contained per-item: one unreachable token must not stop the loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from .agent.runner import Agent, AgentError
from .alerts import Telegram, anomaly_alert, anomaly_fingerprint, wallet_alert
from .analysis.anomaly import candles_from_snapshots, detect_anomalies
from .analysis.causality import explain_move
from .analysis.wallet import analyse_wallet
from .context import Hermes
from .http import SourceError
from .models import Anomaly, Severity, to_dict

log = logging.getLogger("hermes.watch")

# Only these severities are worth interrupting someone for.
ALERT_SEVERITIES = {Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}


@dataclass
class PassResult:
    tokens_checked: int = 0
    wallets_checked: int = 0
    alerts_sent: int = 0
    errors: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []


class Watcher:
    def __init__(self, hermes: Hermes, *, on_event: Callable[[str], None] | None = None):
        self.hermes = hermes
        self.telegram = Telegram(hermes.http, hermes.config)
        self.on_event = on_event or (lambda _: None)
        self._agent: Agent | None = None

    def _log(self, message: str) -> None:
        log.info(message)
        self.on_event(message)

    def targets(self) -> tuple[list[str], list[str]]:
        """Merge the config watchlist with anything added via the CLI."""
        config = self.hermes.config.watch
        db_tokens = [w["address"] for w in self.hermes.db.list_watch("token")]
        db_wallets = [w["address"] for w in self.hermes.db.list_watch("wallet")]
        tokens = list(dict.fromkeys(list(config.tokens) + db_tokens))
        wallets = list(dict.fromkeys(list(config.wallets) + db_wallets))
        return tokens, wallets

    async def run_forever(self) -> None:
        interval = self.hermes.config.watch.interval_seconds
        tokens, wallets = self.targets()
        self._log(
            f"Watching {len(tokens)} token(s) and {len(wallets)} wallet(s) "
            f"every {interval}s. Telegram: {'on' if self.telegram.available else 'off'}."
        )
        if not tokens and not wallets:
            self._log("Watchlist is empty — add entries with `hermes watchlist add`.")
            return

        while True:
            started = time.monotonic()
            result = await self.run_once()
            self._log(
                f"Pass done: {result.tokens_checked} tokens, {result.wallets_checked} wallets, "
                f"{result.alerts_sent} alert(s)"
                + (f", {len(result.errors)} error(s)" if result.errors else "")
            )
            elapsed = time.monotonic() - started
            await asyncio.sleep(max(5.0, interval - elapsed))

    async def run_once(self) -> PassResult:
        tokens, wallets = self.targets()
        result = PassResult()

        for token in tokens:
            try:
                if await self._check_token(token):
                    result.alerts_sent += 1
                result.tokens_checked += 1
            except Exception as exc:  # noqa: BLE001 - one bad token must not stop the pass
                log.warning("token check failed for %s: %s", token, exc)
                result.errors.append(f"{token}: {exc}")

        for wallet in wallets:
            try:
                if await self._check_wallet(wallet):
                    result.alerts_sent += 1
                result.wallets_checked += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("wallet check failed for %s: %s", wallet, exc)
                result.errors.append(f"{wallet}: {exc}")

        return result

    # --- token path ---------------------------------------------------------

    async def _check_token(self, token: str) -> bool:
        meta = await self.hermes.dex.resolve(token)
        self.hermes.db.record_price(
            meta.mint, meta.price_usd, meta.liquidity_usd, meta.volume_24h_usd
        )

        anomaly = await self._detect(meta.mint)
        if anomaly is None or anomaly.severity not in ALERT_SEVERITIES:
            return False

        fingerprint = anomaly_fingerprint(meta.mint, anomaly)
        cooldown = self.hermes.config.watch.alert_cooldown_seconds
        if self.hermes.db.recently_alerted(meta.mint, fingerprint, cooldown):
            log.debug("suppressed duplicate alert for %s", meta.mint)
            return False

        report = await explain_move(self.hermes, meta.mint, anomaly=anomaly)
        narrative = await self._narrate(meta, report)
        body = anomaly_alert(meta, report, narrative=narrative)

        self._log(
            f"ALERT {meta.symbol or meta.mint}: {anomaly.pct_change:+.1f}% "
            f"({anomaly.severity.value})"
        )
        await self.telegram.send(body)
        self.hermes.db.record_alert(
            "token",
            meta.mint,
            fingerprint,
            {"anomaly": to_dict(anomaly), "hypotheses": to_dict(report.hypotheses)},
        )
        return True

    async def _detect(self, mint: str) -> Anomaly | None:
        """Prefer real candles; fall back to our own polling history."""
        thresholds = self.hermes.config.thresholds
        candles = await self.hermes.gmgn.candles(mint, resolution="5m", limit=120)
        if not candles:
            since = int(time.time()) - 24 * 3600
            candles = candles_from_snapshots(
                self.hermes.db.price_history(mint, since_ts=since)
            )
        if len(candles) < 5:
            return None

        # Only alert on something that is still happening.
        recent_cutoff = int(time.time()) - max(1800, self.hermes.config.watch.interval_seconds * 3)
        found = [a for a in detect_anomalies(candles, thresholds) if a.end_ts >= recent_cutoff]
        return found[-1] if found else None

    async def _narrate(self, meta: Any, report: Any) -> str | None:
        """Ask Claude for the alert prose. Falls back to heuristics on failure."""
        if not self.hermes.config.watch.explain_with_agent:
            return None
        available, reason = self.hermes.agent_available()
        if not available:
            log.debug("agent not configured (%s); using heuristics", reason)
            return None
        try:
            if self._agent is None:
                self._agent = Agent(self.hermes)
            return await self._agent.write_alert(
                {"token": to_dict(meta), "analysis": to_dict(report)}
            )
        except (AgentError, Exception) as exc:  # noqa: BLE001
            log.warning("alert narration failed, using heuristics: %s", exc)
            return None

    # --- wallet path --------------------------------------------------------

    async def _check_wallet(self, wallet: str) -> bool:
        if not self.hermes.helius.available:
            return False

        try:
            transactions = await self.hermes.helius.wallet_swaps(wallet, limit=25)
        except SourceError as exc:
            log.debug("wallet swap fetch failed: %s", exc)
            return False

        fresh = [
            tx
            for tx in transactions
            if tx.get("signature")
            and not self.hermes.db.seen_signature(wallet, tx["signature"])
        ]
        for tx in transactions:
            if tx.get("signature"):
                self.hermes.db.record_activity(
                    wallet, tx["signature"], int(tx.get("timestamp") or 0), {"type": tx.get("type")}
                )

        if not fresh:
            return False

        # First sighting of a wallet backfills history without alerting on it.
        if len(fresh) == len(transactions) and len(transactions) >= 25:
            self._log(f"Backfilled history for {wallet}; alerting from the next pass.")
            return False

        report = await analyse_wallet(self.hermes, wallet, swap_limit=25)
        new_swaps = self._summarise_swaps(fresh, wallet)
        if not new_swaps:
            return False

        fingerprint = f"wallet:{fresh[0]['signature']}"
        if self.hermes.db.recently_alerted(wallet, fingerprint, 600):
            return False

        body = wallet_alert(report, new_swaps)
        self._log(f"ALERT wallet {wallet[:8]}…: {len(new_swaps)} new swap(s)")
        await self.telegram.send(body)
        self.hermes.db.record_alert("wallet", wallet, fingerprint, {"swaps": new_swaps})
        return True

    def _summarise_swaps(self, transactions: list[dict], wallet: str) -> list[dict]:
        from .analysis.wallet import _mints_in  # local: shared parsing helper

        summaries: list[dict] = []
        for mint in _mints_in(transactions):
            for swap in self.hermes.helius.parse_swaps(transactions, mint):
                summaries.append(
                    {
                        "token_mint": mint,
                        "symbol": None,
                        "direction": swap.direction,
                        "token_amount": swap.token_amount,
                        "usd_value": swap.usd_value,
                        "signature": swap.signature,
                    }
                )
        return summaries
