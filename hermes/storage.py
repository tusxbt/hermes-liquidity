"""SQLite persistence: watchlist, alert de-duplication, price history.

Kept deliberately small — this is state the daemon needs between runs, not an
analytics warehouse.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    kind        TEXT NOT NULL,          -- 'token' | 'wallet'
    address     TEXT NOT NULL,
    label       TEXT,
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (kind, address)
);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    address     TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    payload     TEXT NOT NULL,
    sent_at     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_lookup ON alerts (address, fingerprint, sent_at);

CREATE TABLE IF NOT EXISTS price_snapshots (
    mint        TEXT NOT NULL,
    ts          INTEGER NOT NULL,
    price_usd   REAL,
    liquidity_usd REAL,
    volume_24h_usd REAL,
    PRIMARY KEY (mint, ts)
);

CREATE TABLE IF NOT EXISTS wallet_activity (
    wallet      TEXT NOT NULL,
    signature   TEXT NOT NULL,
    ts          INTEGER NOT NULL,
    payload     TEXT NOT NULL,
    PRIMARY KEY (wallet, signature)
);
"""


class Storage:
    def __init__(self, path: str = "hermes.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # --- watchlist ----------------------------------------------------------

    def add_watch(self, kind: str, address: str, label: str | None = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO watchlist (kind, address, label, added_at) VALUES (?,?,?,?)",
            (kind, address, label, int(time.time())),
        )
        self.conn.commit()

    def remove_watch(self, kind: str, address: str) -> bool:
        cur = self.conn.execute(
            "DELETE FROM watchlist WHERE kind=? AND address=?", (kind, address)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def list_watch(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            rows = self.conn.execute(
                "SELECT * FROM watchlist WHERE kind=? ORDER BY added_at", (kind,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM watchlist ORDER BY kind, added_at").fetchall()
        return [dict(r) for r in rows]

    # --- alert de-duplication ----------------------------------------------

    def recently_alerted(self, address: str, fingerprint: str, within_seconds: int) -> bool:
        cutoff = int(time.time()) - within_seconds
        row = self.conn.execute(
            "SELECT 1 FROM alerts WHERE address=? AND fingerprint=? AND sent_at>? LIMIT 1",
            (address, fingerprint, cutoff),
        ).fetchone()
        return row is not None

    def record_alert(
        self, kind: str, address: str, fingerprint: str, payload: dict[str, Any]
    ) -> None:
        self.conn.execute(
            "INSERT INTO alerts (kind, address, fingerprint, payload, sent_at) VALUES (?,?,?,?,?)",
            (kind, address, fingerprint, json.dumps(payload, default=str), int(time.time())),
        )
        self.conn.commit()

    def recent_alerts(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM alerts ORDER BY sent_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- price history ------------------------------------------------------

    def record_price(
        self,
        mint: str,
        price_usd: float | None,
        liquidity_usd: float | None = None,
        volume_24h_usd: float | None = None,
        ts: int | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO price_snapshots "
            "(mint, ts, price_usd, liquidity_usd, volume_24h_usd) VALUES (?,?,?,?,?)",
            (mint, ts or int(time.time()), price_usd, liquidity_usd, volume_24h_usd),
        )
        self.conn.commit()

    def price_history(self, mint: str, *, since_ts: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM price_snapshots WHERE mint=? AND ts>=? ORDER BY ts DESC LIMIT ?",
            (mint, since_ts, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # --- wallet activity ----------------------------------------------------

    def seen_signature(self, wallet: str, signature: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM wallet_activity WHERE wallet=? AND signature=?", (wallet, signature)
        ).fetchone()
        return row is not None

    def record_activity(
        self, wallet: str, signature: str, ts: int, payload: dict[str, Any]
    ) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO wallet_activity (wallet, signature, ts, payload) VALUES (?,?,?,?)",
            (wallet, signature, ts, json.dumps(payload, default=str)),
        )
        self.conn.commit()
