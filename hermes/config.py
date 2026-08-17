"""Configuration loading for Hermes.

Config comes from two places, merged in this order (later wins):
  1. config.yaml  -- watchlists, thresholds, tuning knobs (safe to commit)
  2. environment  -- API keys and secrets (never commit)

A .env file in the project root is loaded into os.environ if present, so you
don't need python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATHS = ("config.yaml", "config.yml", "~/.config/hermes/config.yaml")


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader. Existing environment variables win."""
    p = Path(path).expanduser()
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Thresholds:
    """Tuning knobs for anomaly detection and risk scoring."""

    # A move is "notable" once it clears this % over the lookback window.
    pump_pct: float = 25.0
    dump_pct: float = -20.0
    # Volume in the window must be this multiple of the rolling median.
    volume_spike_ratio: float = 3.0
    # Z-score of the window return against recent returns.
    zscore: float = 2.5
    # A single wallet's net flow above this % of pool liquidity is "whale-sized".
    whale_flow_pct_of_liquidity: float = 5.0
    # Holder concentration above this % (excluding pools/burn) is a red flag.
    holder_concentration_pct: float = 40.0
    # Minimum USD liquidity before a token is worth analysing at all.
    min_liquidity_usd: float = 5_000.0


@dataclass(frozen=True)
class HermesModelConfig:
    """NousResearch Hermes, served over any OpenAI-compatible endpoint.

    `base_url` must include the API prefix. Common setups:
      vLLM       http://localhost:8000/v1
      Ollama     http://localhost:11434/v1
      OpenRouter https://openrouter.ai/api/v1   (api_key_env: OPENROUTER_API_KEY)
    """

    base_url: str = "http://localhost:8000/v1"
    model: str = "NousResearch/Hermes-4-70B"
    api_key_env: str = "HERMES_API_KEY"
    max_tokens: int = 4_096
    # Lower than Nous's chat recommendation: tool-call JSON needs to parse, and
    # sampling noise shows up there first.
    temperature: float = 0.3
    # auto = send the tools field and accept either native tool_calls or
    # <tool_call> text; on = require native; off = prompt-embedded schemas only.
    native_tools: str = "auto"
    request_timeout: float = 600.0
    reasoning: bool = False  # Hermes 4 hybrid reasoning


@dataclass(frozen=True)
class ClaudeModelConfig:
    model: str = "claude-opus-5"
    effort: str = "high"  # low | medium | high | xhigh | max
    max_tokens: int = 32_000


@dataclass(frozen=True)
class AgentConfig:
    backend: str = "hermes"  # hermes | claude
    max_iterations: int = 24
    show_thinking: bool = False
    hermes: HermesModelConfig = field(default_factory=HermesModelConfig)
    claude: ClaudeModelConfig = field(default_factory=ClaudeModelConfig)


@dataclass(frozen=True)
class WatchConfig:
    """Settings for the `hermes watch` daemon."""

    interval_seconds: int = 300
    tokens: list[str] = field(default_factory=list)
    wallets: list[str] = field(default_factory=list)
    # Re-alerting on the same token is suppressed for this long.
    alert_cooldown_seconds: int = 3600
    # Ask Claude to write the alert narrative (costs tokens; heuristics-only if False).
    explain_with_agent: bool = True


@dataclass(frozen=True)
class Config:
    # --- secrets (env only) ---
    anthropic_api_key: str | None = None
    helius_api_key: str | None = None
    x_bearer_token: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None

    # --- endpoints ---
    solana_rpc_url: str = "https://api.mainnet-beta.solana.com"

    # --- behaviour ---
    thresholds: Thresholds = field(default_factory=Thresholds)
    agent: AgentConfig = field(default_factory=AgentConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)

    db_path: str = "hermes.db"
    http_timeout: float = 30.0
    cache_ttl_seconds: int = 30
    # gmgn is an unofficial endpoint behind Cloudflare; off by default.
    enable_gmgn: bool = True

    @property
    def helius_rpc_url(self) -> str:
        if self.helius_api_key:
            return f"https://mainnet.helius-rpc.com/?api-key={self.helius_api_key}"
        return self.solana_rpc_url

    def missing_for(self, feature: str) -> list[str]:
        """Return the env vars needed for a feature that aren't set."""
        needs = {
            "agent": [("ANTHROPIC_API_KEY", self.anthropic_api_key)],
            "helius": [("HELIUS_API_KEY", self.helius_api_key)],
            "lore": [("X_BEARER_TOKEN", self.x_bearer_token)],
            "telegram": [
                ("TELEGRAM_BOT_TOKEN", self.telegram_bot_token),
                ("TELEGRAM_CHAT_ID", self.telegram_chat_id),
            ],
        }
        return [name for name, value in needs.get(feature, []) if not value]


def _dataclass_from(cls: Any, data: dict[str, Any] | None, base: Any) -> Any:
    """Apply a dict of overrides onto an existing dataclass instance.

    Nested dataclass fields (agent.hermes, agent.claude) recurse, so a YAML block
    that sets one key keeps the defaults for its siblings.

    Keys whose value is null are dropped so the field keeps its default. This
    matters because a YAML list whose entries are all commented out parses as
    `None`, not `[]` — and `tokens: None` would otherwise break every caller
    that iterates it.
    """
    if not data:
        return base
    fields = cls.__dataclass_fields__
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown keys in {cls.__name__.lower()} config: {sorted(unknown)}")

    overrides: dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            continue
        current = getattr(base, key)
        if hasattr(current, "__dataclass_fields__"):
            if not isinstance(value, dict):
                raise ValueError(f"{cls.__name__.lower()}.{key} must be a mapping")
            overrides[key] = _dataclass_from(type(current), value, current)
        else:
            overrides[key] = value
    return replace(base, **overrides) if overrides else base


def _find_config_file(explicit: str | None) -> Path | None:
    candidates = [explicit] if explicit else list(DEFAULT_CONFIG_PATHS)
    for candidate in candidates:
        if not candidate:
            continue
        p = Path(candidate).expanduser()
        if p.is_file():
            return p
    if explicit:
        raise FileNotFoundError(f"config file not found: {explicit}")
    return None


def load_config(path: str | None = None, *, env_file: str = ".env") -> Config:
    """Load config from YAML + environment."""
    load_dotenv(env_file)

    raw: dict[str, Any] = {}
    config_file = _find_config_file(path)
    if config_file:
        raw = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{config_file} must contain a YAML mapping at the top level")

    cfg = Config(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        helius_api_key=os.getenv("HELIUS_API_KEY"),
        x_bearer_token=os.getenv("X_BEARER_TOKEN"),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
    )

    cfg = replace(
        cfg,
        solana_rpc_url=os.getenv("SOLANA_RPC_URL") or raw.get("solana_rpc_url", cfg.solana_rpc_url),
        db_path=raw.get("db_path", cfg.db_path),
        http_timeout=float(raw.get("http_timeout", cfg.http_timeout)),
        cache_ttl_seconds=int(raw.get("cache_ttl_seconds", cfg.cache_ttl_seconds)),
        enable_gmgn=bool(raw.get("enable_gmgn", cfg.enable_gmgn)),
        thresholds=_dataclass_from(Thresholds, raw.get("thresholds"), cfg.thresholds),
        agent=_dataclass_from(AgentConfig, raw.get("agent"), cfg.agent),
        watch=_dataclass_from(WatchConfig, raw.get("watch"), cfg.watch),
    )
    return cfg
