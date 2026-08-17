"""Hermes — an onchain intelligence agent for Solana liquidity providers.

Layers, from the bottom up:
  sources/   one module per upstream API, returning `models` types
  analysis/  deterministic heuristics (no model calls) — the evidence
  agent/     Claude reads that evidence and writes the verdict
  alerts/    composition and Telegram delivery
"""

from .config import Config, load_config
from .context import Hermes

__version__ = "0.1.0"
__all__ = ["Config", "Hermes", "load_config", "__version__"]
