"""Domain types shared across sources, analysis and the agent.

These are deliberately plain dataclasses: every one of them has to survive a
round-trip to JSON so it can be handed to Claude as a tool result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

SOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
STABLE_MINTS = {USDC_MINT, "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_dict(obj: Any) -> Any:
    """JSON-safe conversion used when handing results to the model."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


class Direction(str, Enum):
    PUMP = "pump"
    DUMP = "dump"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Candle:
    """One OHLCV bar. `ts` is a unix timestamp in seconds."""

    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class TokenMeta:
    mint: str
    symbol: str | None = None
    name: str | None = None
    decimals: int | None = None
    supply: float | None = None
    price_usd: float | None = None
    market_cap_usd: float | None = None
    fdv_usd: float | None = None
    liquidity_usd: float | None = None
    volume_24h_usd: float | None = None
    price_change_24h_pct: float | None = None
    price_change_1h_pct: float | None = None
    price_change_5m_pct: float | None = None
    created_at: datetime | None = None
    pair_address: str | None = None
    dex: str | None = None
    socials: dict[str, str] = field(default_factory=dict)
    websites: list[str] = field(default_factory=list)


@dataclass
class MintAuthority:
    """Parsed from the SPL Mint account. The classic rug preconditions."""

    mint_authority: str | None
    freeze_authority: str | None
    supply_raw: int
    decimals: int
    is_initialized: bool

    @property
    def can_mint_more(self) -> bool:
        return self.mint_authority is not None

    @property
    def can_freeze(self) -> bool:
        return self.freeze_authority is not None


@dataclass
class Holder:
    address: str
    amount: float
    pct_of_supply: float
    label: str | None = None  # "pool", "burn", "creator", ...


@dataclass
class RiskFlag:
    code: str
    severity: Severity
    detail: str


@dataclass
class TokenReport:
    meta: TokenMeta
    authority: MintAuthority | None = None
    top_holders: list[Holder] = field(default_factory=list)
    concentration_pct: float | None = None  # top-10 excluding pool/burn
    risk_flags: list[RiskFlag] = field(default_factory=list)
    risk_score: int = 0  # 0 (clean) .. 100 (avoid)
    notes: list[str] = field(default_factory=list)


@dataclass
class Swap:
    """Normalised swap event, whichever source it came from."""

    signature: str
    ts: int
    wallet: str
    token_mint: str
    direction: str  # "buy" or "sell" from the wallet's perspective
    token_amount: float
    quote_amount: float  # in SOL or USD depending on `quote_mint`
    quote_mint: str
    usd_value: float | None = None
    source: str = "helius"


@dataclass
class LiquidityEvent:
    signature: str
    ts: int
    wallet: str
    kind: str  # "add" or "remove"
    description: str
    usd_value: float | None = None


@dataclass
class Anomaly:
    """A detected pump or dump window."""

    direction: Direction
    severity: Severity
    start_ts: int
    end_ts: int
    price_start: float
    price_end: float
    pct_change: float
    volume: float
    volume_ratio: float  # vs rolling median
    zscore: float

    @property
    def window_minutes(self) -> float:
        return (self.end_ts - self.start_ts) / 60.0


@dataclass
class CauseHypothesis:
    """One candidate explanation for a price move, with its evidence."""

    label: str
    confidence: float  # 0..1
    evidence: list[str] = field(default_factory=list)
    actors: list[str] = field(default_factory=list)  # wallet addresses


@dataclass
class CausalReport:
    mint: str
    anomaly: Anomaly | None
    hypotheses: list[CauseHypothesis] = field(default_factory=list)
    net_flows: dict[str, float] = field(default_factory=dict)  # wallet -> net USD
    top_buyers: list[dict[str, Any]] = field(default_factory=list)
    top_sellers: list[dict[str, Any]] = field(default_factory=list)
    liquidity_events: list[LiquidityEvent] = field(default_factory=list)
    lore: dict[str, Any] = field(default_factory=dict)
    summary: str | None = None  # filled in by the agent, not the heuristics


@dataclass
class Position:
    mint: str
    symbol: str | None
    amount: float
    price_usd: float | None
    value_usd: float | None


@dataclass
class TokenPnL:
    mint: str
    symbol: str | None
    bought_tokens: float
    sold_tokens: float
    cost_usd: float
    proceeds_usd: float
    realized_pnl_usd: float
    remaining_tokens: float
    unrealized_pnl_usd: float | None
    trades: int


@dataclass
class WalletReport:
    address: str
    sol_balance: float | None = None
    positions: list[Position] = field(default_factory=list)
    portfolio_value_usd: float | None = None
    pnl: list[TokenPnL] = field(default_factory=list)
    realized_pnl_usd: float = 0.0
    win_rate: float | None = None
    trade_count: int = 0
    distinct_tokens: int = 0
    first_seen: datetime | None = None
    last_active: datetime | None = None
    smart_money_score: int = 0  # 0..100
    labels: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class LoreReport:
    """The narrative layer: what people are saying and why it might matter."""

    mint: str
    symbol: str | None
    socials: dict[str, str] = field(default_factory=dict)
    posts: list[dict[str, Any]] = field(default_factory=list)
    mention_count: int = 0
    mention_velocity: float | None = None  # posts/hour over the window
    top_accounts: list[dict[str, Any]] = field(default_factory=list)
    narrative: str | None = None  # filled in by the agent
    notes: list[str] = field(default_factory=list)


@dataclass
class PoolMetrics:
    """LP-side view of a pool: what a liquidity provider actually cares about."""

    pair_address: str
    dex: str | None
    base_symbol: str | None
    quote_symbol: str | None
    liquidity_usd: float | None
    volume_24h_usd: float | None
    fee_rate: float
    fee_apr_pct: float | None
    volume_to_tvl: float | None
    price_volatility_24h_pct: float | None
    est_impermanent_loss_pct: float | None
    txns_24h: int | None
    warnings: list[str] = field(default_factory=list)
