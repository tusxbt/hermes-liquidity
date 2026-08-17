"""Token due diligence: authorities, holder concentration, liquidity quality.

The output is a risk score plus the specific flags behind it. The flags matter
more than the number — "top holder owns 31%" is actionable, "risk 62" is not.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..config import Thresholds
from ..context import Hermes
from ..http import SourceError
from ..models import Holder, MintAuthority, RiskFlag, Severity, TokenMeta, TokenReport
from ..sources.rpc import BURN_ADDRESSES

log = logging.getLogger("hermes.token")

# Weight each flag contributes to the 0-100 risk score.
FLAG_WEIGHTS: dict[str, int] = {
    "mint_authority_live": 30,
    "freeze_authority_live": 25,
    "holder_concentration": 20,
    "single_whale": 15,
    "thin_liquidity": 15,
    "very_new": 10,
    "low_volume": 5,
    "no_socials": 5,
    "exit_slippage": 15,
}


async def analyse_token(
    hermes: Hermes, mint_or_symbol: str, *, deep: bool = True
) -> TokenReport:
    """Build a full dossier for one token."""
    thresholds = hermes.config.thresholds
    meta = await hermes.dex.resolve(mint_or_symbol)
    mint = meta.mint
    report = TokenReport(meta=meta)

    authority_task = asyncio.create_task(_safe(hermes.rpc.mint_authority(mint)))
    holders_task = (
        asyncio.create_task(_top_holders(hermes, mint, meta))
        if deep
        else None
    )
    depth_task = (
        asyncio.create_task(_safe(hermes.jupiter.depth_check(mint, usd_size=1_000.0)))
        if deep
        else None
    )

    report.authority = await authority_task
    if holders_task:
        report.top_holders, report.concentration_pct = await holders_task
    depth = await depth_task if depth_task else None

    report.risk_flags = _build_flags(meta, report.authority, report.concentration_pct,
                                     report.top_holders, depth, thresholds)
    report.risk_score = min(100, sum(FLAG_WEIGHTS.get(f.code, 5) for f in report.risk_flags))

    if depth:
        report.notes.append(
            f"Exit test: selling $1,000 returns ${depth['received_usd']:,.0f} "
            f"({depth['slippage_pct']}% slippage)."
        )
    if hermes.gmgn.enabled:
        gmgn_info = await hermes.gmgn.token_info(mint)
        if gmgn_info:
            report.notes.append(_gmgn_note(gmgn_info))
        elif hermes.gmgn.last_error:
            report.notes.append(f"GMGN unavailable ({hermes.gmgn.last_error}); "
                                "holder data is from RPC only.")
    return report


async def _safe(coro: Any) -> Any:
    try:
        return await coro
    except SourceError as exc:
        log.debug("source failed: %s", exc)
        return None


async def _top_holders(
    hermes: Hermes, mint: str, meta: TokenMeta
) -> tuple[list[Holder], float | None]:
    """Resolve the largest token accounts to owner wallets and label the ones
    that aren't real holders (the pool itself, burn addresses)."""
    try:
        accounts = await hermes.rpc.largest_token_accounts(mint)
        supply = await hermes.rpc.token_supply(mint)
    except SourceError as exc:
        log.debug("holder lookup failed: %s", exc)
        return [], None

    if not accounts or supply <= 0:
        return [], None

    owners = await asyncio.gather(
        *(_safe(hermes.rpc.token_account_owner(a["address"])) for a in accounts[:15])
    )

    holders: list[Holder] = []
    for account, owner in zip(accounts, owners):
        amount = float((account.get("uiAmount") or 0))
        if amount <= 0:
            continue
        address = owner or account["address"]
        holders.append(
            Holder(
                address=address,
                amount=amount,
                pct_of_supply=round(amount / supply * 100, 2),
                label=_label_holder(address, meta),
            )
        )

    real = [h for h in holders if h.label is None]
    concentration = round(sum(h.pct_of_supply for h in real[:10]), 2) if real else 0.0
    return holders, concentration


def _label_holder(address: str, meta: TokenMeta) -> str | None:
    if address in BURN_ADDRESSES:
        return "burn"
    if meta.pair_address and address == meta.pair_address:
        return "pool"
    return None


def _build_flags(
    meta: TokenMeta,
    authority: MintAuthority | None,
    concentration: float | None,
    holders: list[Holder],
    depth: dict[str, Any] | None,
    thresholds: Thresholds,
) -> list[RiskFlag]:
    flags: list[RiskFlag] = []

    if authority and authority.can_mint_more:
        flags.append(
            RiskFlag(
                "mint_authority_live",
                Severity.CRITICAL,
                f"Mint authority is still active ({authority.mint_authority}). "
                "Supply can be inflated at will.",
            )
        )
    if authority and authority.can_freeze:
        flags.append(
            RiskFlag(
                "freeze_authority_live",
                Severity.HIGH,
                f"Freeze authority is still active ({authority.freeze_authority}). "
                "Your token account can be frozen.",
            )
        )

    if concentration is not None and concentration >= thresholds.holder_concentration_pct:
        flags.append(
            RiskFlag(
                "holder_concentration",
                Severity.HIGH,
                f"Top 10 non-pool holders control {concentration}% of supply.",
            )
        )

    real_holders = [h for h in holders if h.label is None]
    if real_holders and real_holders[0].pct_of_supply >= 15:
        top = real_holders[0]
        flags.append(
            RiskFlag(
                "single_whale",
                Severity.HIGH,
                f"Single wallet {top.address} holds {top.pct_of_supply}% of supply.",
            )
        )

    if meta.liquidity_usd is not None and meta.liquidity_usd < thresholds.min_liquidity_usd:
        flags.append(
            RiskFlag(
                "thin_liquidity",
                Severity.HIGH,
                f"Only ${meta.liquidity_usd:,.0f} of liquidity — an LP position here "
                "cannot be exited at size.",
            )
        )

    if meta.created_at:
        from ..models import utcnow

        age_hours = (utcnow() - meta.created_at).total_seconds() / 3600
        if age_hours < 24:
            flags.append(
                RiskFlag("very_new", Severity.MEDIUM, f"Pair is {age_hours:.1f} hours old.")
            )

    if meta.volume_24h_usd is not None and meta.liquidity_usd:
        if meta.volume_24h_usd < meta.liquidity_usd * 0.1:
            flags.append(
                RiskFlag(
                    "low_volume",
                    Severity.LOW,
                    f"24h volume (${meta.volume_24h_usd:,.0f}) is under 10% of liquidity — "
                    "fee income will be negligible.",
                )
            )

    if not meta.socials and not meta.websites:
        flags.append(RiskFlag("no_socials", Severity.LOW, "No socials or website listed."))

    if depth and (depth.get("slippage_pct") or 0) > 10:
        flags.append(
            RiskFlag(
                "exit_slippage",
                Severity.HIGH,
                f"A $1,000 exit costs {depth['slippage_pct']}% in slippage.",
            )
        )

    return flags


def _gmgn_note(info: dict[str, Any]) -> str:
    bits = []
    for key, label in (
        ("holder_count", "holders"),
        ("top_10_holder_rate", "top-10 share"),
        ("renounced_mint", "mint renounced"),
        ("burn_ratio", "LP burn ratio"),
    ):
        if info.get(key) is not None:
            bits.append(f"{label}={info[key]}")
    return "GMGN: " + ", ".join(bits) if bits else "GMGN returned no extra fields."
