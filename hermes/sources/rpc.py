"""Solana JSON-RPC client.

Used for the things that must come from chain state rather than an indexer:
mint/freeze authority, supply, largest token accounts, wallet balances.
Works against the public endpoint; automatically uses Helius when a key is set.
"""

from __future__ import annotations

import base64
import struct
from typing import Any

from ..http import HttpClient, SourceError
from ..models import MintAuthority

SOURCE = "solana-rpc"

TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
BURN_ADDRESSES = {
    "11111111111111111111111111111111",
    "1nc1nerator11111111111111111111111111111111",
}

# SPL Mint account layout (82 bytes)
_MINT_LAYOUT = struct.Struct("<I32sQBBI32s")


class SolanaRpc:
    def __init__(self, http: HttpClient, url: str):
        self.http = http
        self.url = url
        self._id = 0

    async def call(self, method: str, params: list[Any], *, cache: bool = True) -> Any:
        self._id += 1
        payload = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        data = await self.http.post_json(self.url, source=SOURCE, json_body=payload, cache=cache)
        if "error" in data:
            err = data["error"]
            raise SourceError(SOURCE, f"{method}: {err.get('message', err)}")
        return data.get("result")

    # --- mint / token state -------------------------------------------------

    async def mint_authority(self, mint: str) -> MintAuthority:
        result = await self.call(
            "getAccountInfo", [mint, {"encoding": "base64", "commitment": "confirmed"}]
        )
        value = (result or {}).get("value")
        if not value:
            raise SourceError(SOURCE, f"mint account not found: {mint}")

        raw = base64.b64decode(value["data"][0])
        if len(raw) < _MINT_LAYOUT.size:
            raise SourceError(SOURCE, f"account {mint} is not an SPL mint")

        (
            mint_auth_option,
            mint_auth_bytes,
            supply,
            decimals,
            initialized,
            freeze_auth_option,
            freeze_auth_bytes,
        ) = _MINT_LAYOUT.unpack(raw[: _MINT_LAYOUT.size])

        return MintAuthority(
            mint_authority=_b58(mint_auth_bytes) if mint_auth_option == 1 else None,
            freeze_authority=_b58(freeze_auth_bytes) if freeze_auth_option == 1 else None,
            supply_raw=supply,
            decimals=decimals,
            is_initialized=bool(initialized),
        )

    async def token_supply(self, mint: str) -> float:
        result = await self.call("getTokenSupply", [mint])
        return float((result or {}).get("value", {}).get("uiAmount") or 0.0)

    async def largest_token_accounts(self, mint: str) -> list[dict[str, Any]]:
        """Top 20 token accounts by balance. Note these are *token accounts*,
        so we resolve each one to its owner wallet separately."""
        result = await self.call("getTokenLargestAccounts", [mint])
        return (result or {}).get("value") or []

    async def token_account_owner(self, token_account: str) -> str | None:
        result = await self.call(
            "getAccountInfo", [token_account, {"encoding": "jsonParsed"}]
        )
        value = (result or {}).get("value")
        if not value:
            return None
        parsed = (value.get("data") or {}).get("parsed") or {}
        return (parsed.get("info") or {}).get("owner")

    # --- wallet state -------------------------------------------------------

    async def sol_balance(self, wallet: str) -> float:
        result = await self.call("getBalance", [wallet])
        return float((result or {}).get("value", 0)) / 1e9

    async def token_accounts_by_owner(self, wallet: str) -> list[dict[str, Any]]:
        holdings: list[dict[str, Any]] = []
        for program in (TOKEN_PROGRAM, TOKEN_2022_PROGRAM):
            try:
                result = await self.call(
                    "getTokenAccountsByOwner",
                    [wallet, {"programId": program}, {"encoding": "jsonParsed"}],
                )
            except SourceError:
                continue
            for account in (result or {}).get("value", []):
                info = (
                    ((account.get("account") or {}).get("data") or {}).get("parsed") or {}
                ).get("info") or {}
                amount = (info.get("tokenAmount") or {}).get("uiAmount")
                if not amount:
                    continue
                holdings.append(
                    {
                        "mint": info.get("mint"),
                        "amount": float(amount),
                        "decimals": (info.get("tokenAmount") or {}).get("decimals"),
                    }
                )
        return holdings

    async def signatures_for_address(
        self, address: str, *, limit: int = 100, before: str | None = None
    ) -> list[dict[str, Any]]:
        opts: dict[str, Any] = {"limit": min(limit, 1000)}
        if before:
            opts["before"] = before
        return await self.call("getSignaturesForAddress", [address, opts]) or []


_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _b58(raw: bytes) -> str:
    """Base58-encode 32 raw bytes into a Solana pubkey string."""
    num = int.from_bytes(raw, "big")
    out = ""
    while num > 0:
        num, rem = divmod(num, 58)
        out = _B58_ALPHABET[rem] + out
    # Leading zero bytes become leading '1's.
    for byte in raw:
        if byte != 0:
            break
        out = "1" + out
    return out or "1"
