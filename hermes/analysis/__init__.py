"""Analysis layer. Heuristics only — no model calls happen here.

Keeping these deterministic means `hermes token`, `hermes why` and the watch
daemon all work without an Anthropic key; the agent adds narrative on top.
"""

from .anomaly import detect_anomalies, latest_anomaly
from .causality import explain_move
from .lore import read_lore
from .lp import analyse_pool, fee_apr_pct, impermanent_loss_pct
from .token import analyse_token
from .wallet import analyse_wallet, compute_pnl, score_wallet

__all__ = [
    "analyse_pool",
    "analyse_token",
    "analyse_wallet",
    "compute_pnl",
    "detect_anomalies",
    "explain_move",
    "fee_apr_pct",
    "impermanent_loss_pct",
    "latest_anomaly",
    "read_lore",
    "score_wallet",
]
