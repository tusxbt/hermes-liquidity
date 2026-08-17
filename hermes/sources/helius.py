"""Helius Enhanced Transactions — parsed swaps and liquidity events.

The public RPC gives you raw instruction data; Helius hands back a decoded
`events.swap` object. That decoding is what makes "who actually sold into this
dump" answerable, so this is the single highest-value API key to have.

Docs: https://docs.helius.dev/api-reference/enhanced-transactions-api
"""

from __future__ import annotations

from typing import Any, Iterable

from ..http import HttpClient, SourceError
from ..models import STABLE_MINTS, SOL_MINT, LiquidityEvent, Swap

SOURCE = "helius"
BASE = "https://api.helius.xyz/v0"

ADD_LIQUIDITY_TYPES = {"ADD_LIQUIDITY", "DEPOSIT", "ADD_TO_POOL", "CREATE_POOL"}
REMOVE_LIQUIDITY_TYPES = {"REMOVE_LIQUIDITY", "WITHDRAW", "WITHDRAW_FROM_POOL"}


def _amount(entry: dict[str, Any]) -> float:
    raw = entry.get("rawTokenAmount") or {}
    try:
        return float(raw.get("tokenAmount", 0)) / (10 ** int(raw.get("decimals", 0)))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _match_mint(entries: Iterable[dict[str, Any]], mint: str) -> dict[str, Any] | None:
    for entry in entries or []:
        if entry.get("mint") == mint:
            return entry
    return None


def _quote_side(swap: dict[str, Any], side: str) -> tuple[float, str]:
    """Extract the SOL/stable leg of a swap. `side` is 'input' or 'output'."""
    native = swap.get(f"native{side.capitalize()}") or {}
    if native.get("amount"):
        try:
            return float(native["amount"]) / 1e9, SOL_MINT
        except (TypeError, ValueError):
            pass
    for entry in swap.get(f"token{side.capitalize()}s") or []:
        if entry.get("mint") in STABLE_MINTS or entry.get("mint") == SOL_MINT:
            return _amount(entry), entry["mint"]
    return 0.0, SOL_MINT


class Helius:
    def __init__(self, http: HttpClient, api_key: str | None):
        self.http = http
        self.api_key = api_key

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _require_key(self) -> str:
        if not self.api_key:
            raise SourceError(SOURCE, "HELIUS_API_KEY is not set")
        return self.api_key

    async def transactions(
        self,
        address: str,
        *,
        limit: int = 100,
        tx_type: str | None = None,
        before: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        key = self._require_key()
        params: dict[str, Any] = {"api-key": key, "limit": min(limit, 100)}
        if tx_type:
            params["type"] = tx_type
        if before:
            params["before"] = before
        if until:
            params["until"] = until
        data = await self.http.get_json(
            f"{BASE}/addresses/{address}/transactions", source=SOURCE, params=params
        )
        return data if isinstance(data, list) else []

    async def transactions_since(
        self, address: str, since_ts: int, *, max_pages: int = 5, tx_type: str | None = None
    ) -> list[dict[str, Any]]:
        """Page backwards until we pass `since_ts`. Helius returns newest first.

        Deduplicates by signature: net-flow figures are what conclusions rest on,
        so a page boundary that overlaps must not double-count a transaction.
        """
        collected: list[dict[str, Any]] = []
        seen: set[str] = set()
        before: str | None = None

        for _ in range(max_pages):
            page = await self.transactions(address, limit=100, tx_type=tx_type, before=before)
            if not page:
                break

            new_in_page = 0
            for tx in page:
                signature = tx.get("signature")
                if not signature or signature in seen:
                    continue
                seen.add(signature)
                collected.append(tx)
                new_in_page += 1

            # No progress means the cursor isn't advancing; stop rather than loop.
            if new_in_page == 0:
                break

            oldest = page[-1]
            if int(oldest.get("timestamp") or 0) < since_ts:
                break
            before = oldest.get("signature")
            if not before:
                break

        return [tx for tx in collected if int(tx.get("timestamp") or 0) >= since_ts]

    # --- normalisation ------------------------------------------------------

    def parse_swaps(self, transactions: list[dict[str, Any]], mint: str) -> list[Swap]:
        """Turn raw Helius transactions into Swaps involving `mint`."""
        swaps: list[Swap] = []
        for tx in transactions:
            swap = ((tx.get("events") or {}).get("swap")) or {}
            legs = [swap] + list(swap.get("innerSwaps") or [])
            for leg in legs:
                parsed = self._parse_leg(tx, leg, mint)
                if parsed:
                    swaps.append(parsed)
                    break  # one normalised swap per transaction
        return swaps

    def _parse_leg(
        self, tx: dict[str, Any], leg: dict[str, Any], mint: str
    ) -> Swap | None:
        out_entry = _match_mint(leg.get("tokenOutputs") or [], mint)
        in_entry = _match_mint(leg.get("tokenInputs") or [], mint)
        if not out_entry and not in_entry:
            return None

        if out_entry:  # wallet received the token
            direction, entry = "buy", out_entry
            quote_amount, quote_mint = _quote_side(leg, "input")
        else:
            direction, entry = "sell", in_entry
            quote_amount, quote_mint = _quote_side(leg, "output")

        wallet = (
            entry.get("userAccount")
            or tx.get("feePayer")
            or ""
        )
        token_amount = _amount(entry)
        if token_amount <= 0:
            return None

        return Swap(
            signature=tx.get("signature", ""),
            ts=int(tx.get("timestamp") or 0),
            wallet=wallet,
            token_mint=mint,
            direction=direction,
            token_amount=token_amount,
            quote_amount=quote_amount,
            quote_mint=quote_mint,
        )

    def parse_liquidity_events(self, transactions: list[dict[str, Any]]) -> list[LiquidityEvent]:
        events: list[LiquidityEvent] = []
        for tx in transactions:
            tx_type = (tx.get("type") or "").upper()
            if tx_type in ADD_LIQUIDITY_TYPES:
                kind = "add"
            elif tx_type in REMOVE_LIQUIDITY_TYPES:
                kind = "remove"
            else:
                continue
            events.append(
                LiquidityEvent(
                    signature=tx.get("signature", ""),
                    ts=int(tx.get("timestamp") or 0),
                    wallet=tx.get("feePayer", ""),
                    kind=kind,
                    description=tx.get("description") or tx_type,
                )
            )
        return events

    async def wallet_swaps(self, wallet: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return await self.transactions(wallet, limit=limit, tx_type="SWAP")
