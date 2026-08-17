"""Tests for config loading, storage, base58 encoding and swap parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes.agent.tools import TOOLS, tool_schemas
from hermes.alerts.format import anomaly_fingerprint
from hermes.config import Config, Thresholds, load_config
from hermes.models import SOL_MINT, Anomaly, Direction, Severity, to_dict
from hermes.sources.helius import Helius
from hermes.sources.rpc import _b58
from hermes.storage import Storage

# --- config -----------------------------------------------------------------


def test_yaml_overrides_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "thresholds:\n  pump_pct: 60.0\n"
        "agent:\n  backend: claude\n  claude:\n    effort: max\n"
        "watch:\n  interval_seconds: 30\n"
    )
    config = load_config(str(config_file), env_file=str(tmp_path / "missing.env"))
    assert config.thresholds.pump_pct == 60.0
    assert config.thresholds.dump_pct == Thresholds().dump_pct  # untouched default
    assert config.agent.backend == "claude"
    assert config.agent.claude.effort == "max"
    assert config.watch.interval_seconds == 30


def test_unknown_config_key_is_rejected(tmp_path: Path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("thresholds:\n  pmup_pct: 60.0\n")  # typo
    with pytest.raises(ValueError, match="pmup_pct"):
        load_config(str(config_file), env_file=str(tmp_path / "missing.env"))


def test_missing_explicit_config_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "nope.yaml"), env_file=str(tmp_path / "missing.env"))


def test_dotenv_is_loaded_without_overriding_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HELIUS_API_KEY", "from-environment")
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('HELIUS_API_KEY=from-file\nX_BEARER_TOKEN="quoted-value"\n')

    config = load_config(None, env_file=str(env_file))
    assert config.helius_api_key == "from-environment"  # real env wins
    assert config.x_bearer_token == "quoted-value"


def test_helius_rpc_url_switches_with_key():
    assert Config().helius_rpc_url.startswith("https://api.mainnet-beta")
    assert "helius" in Config(helius_api_key="abc").helius_rpc_url


def test_missing_for_reports_absent_keys():
    config = Config(telegram_bot_token="present")
    assert config.missing_for("telegram") == ["TELEGRAM_CHAT_ID"]
    assert config.missing_for("agent") == ["ANTHROPIC_API_KEY"]


# --- storage ----------------------------------------------------------------


@pytest.fixture()
def store(tmp_path: Path) -> Storage:
    storage = Storage(str(tmp_path / "test.db"))
    yield storage
    storage.close()


def test_watchlist_roundtrip(store: Storage):
    store.add_watch("token", "MintA", "TESTA")
    store.add_watch("wallet", "WalletA")
    assert len(store.list_watch()) == 2
    assert len(store.list_watch("token")) == 1
    assert store.remove_watch("token", "MintA") is True
    assert store.remove_watch("token", "MintA") is False


def test_watchlist_add_is_idempotent(store: Storage):
    store.add_watch("token", "MintA", "first")
    store.add_watch("token", "MintA", "second")
    entries = store.list_watch("token")
    assert len(entries) == 1
    assert entries[0]["label"] == "second"


def test_alert_dedup_respects_cooldown(store: Storage):
    assert store.recently_alerted("MintA", "fp1", 3600) is False
    store.record_alert("token", "MintA", "fp1", {"x": 1})
    assert store.recently_alerted("MintA", "fp1", 3600) is True
    # A different move on the same token still gets through.
    assert store.recently_alerted("MintA", "fp2", 3600) is False
    # And a zero-second window means nothing is suppressed.
    assert store.recently_alerted("MintA", "fp1", 0) is False


def test_price_history_is_ordered_ascending(store: Storage):
    for ts, price in ((300, 3.0), (100, 1.0), (200, 2.0)):
        store.record_price("MintA", price, ts=ts)
    history = store.price_history("MintA")
    assert [row["ts"] for row in history] == [100, 200, 300]


def test_signature_tracking(store: Storage):
    assert store.seen_signature("WalletA", "sig1") is False
    store.record_activity("WalletA", "sig1", 100, {})
    assert store.seen_signature("WalletA", "sig1") is True
    store.record_activity("WalletA", "sig1", 100, {})  # must not raise


# --- base58 -----------------------------------------------------------------


def test_b58_encodes_known_pubkeys():
    # The system program is 32 zero bytes.
    assert _b58(bytes(32)) == "1" * 32
    # Round-trip a known key through its raw bytes.
    import base64

    raw = base64.b64decode("BqfVFMJ8ArfF0aUqLL7dhH9hkVpgAqTBHkznLGZbEXA=")
    assert len(_b58(raw)) in (43, 44)


# --- swap parsing -----------------------------------------------------------


def helius_swap_tx(mint: str, *, buying: bool) -> dict:
    """A Helius transaction in the shape the Enhanced API actually returns."""
    token_leg = {
        "userAccount": "TraderWallet111111111111111111111111111",
        "tokenAccount": "TokenAccount1111111111111111111111111",
        "mint": mint,
        "rawTokenAmount": {"tokenAmount": "1500000000", "decimals": 6},
    }
    swap: dict = {"innerSwaps": []}
    if buying:
        swap["nativeInput"] = {"account": "TraderWallet111111111111111111111111111",
                               "amount": "2000000000"}
        swap["tokenOutputs"] = [token_leg]
        swap["tokenInputs"] = []
    else:
        swap["nativeOutput"] = {"account": "TraderWallet111111111111111111111111111",
                                "amount": "2000000000"}
        swap["tokenInputs"] = [token_leg]
        swap["tokenOutputs"] = []
    return {
        "signature": "SigAbc",
        "timestamp": 1_700_000_000,
        "feePayer": "TraderWallet111111111111111111111111111",
        "type": "SWAP",
        "events": {"swap": swap},
    }


def test_parse_buy_swap():
    helius = Helius(http=None, api_key="test")  # type: ignore[arg-type]
    (parsed,) = helius.parse_swaps([helius_swap_tx("MintX", buying=True)], "MintX")
    assert parsed.direction == "buy"
    assert parsed.token_amount == 1_500.0       # 1500000000 / 10^6
    assert parsed.quote_amount == 2.0           # 2000000000 lamports
    assert parsed.quote_mint == SOL_MINT
    assert parsed.wallet == "TraderWallet111111111111111111111111111"


def test_parse_sell_swap():
    helius = Helius(http=None, api_key="test")  # type: ignore[arg-type]
    (parsed,) = helius.parse_swaps([helius_swap_tx("MintX", buying=False)], "MintX")
    assert parsed.direction == "sell"
    assert parsed.quote_amount == 2.0


def test_parse_ignores_other_mints():
    helius = Helius(http=None, api_key="test")  # type: ignore[arg-type]
    assert helius.parse_swaps([helius_swap_tx("MintX", buying=True)], "MintOther") == []


def test_parse_liquidity_events():
    helius = Helius(http=None, api_key="test")  # type: ignore[arg-type]
    events = helius.parse_liquidity_events(
        [
            {"signature": "s1", "timestamp": 1, "feePayer": "W1", "type": "REMOVE_LIQUIDITY",
             "description": "removed"},
            {"signature": "s2", "timestamp": 2, "feePayer": "W2", "type": "ADD_LIQUIDITY",
             "description": "added"},
            {"signature": "s3", "timestamp": 3, "feePayer": "W3", "type": "TRANSFER"},
        ]
    )
    assert [e.kind for e in events] == ["remove", "add"]


def test_parse_handles_malformed_transactions():
    helius = Helius(http=None, api_key="test")  # type: ignore[arg-type]
    assert helius.parse_swaps([{}, {"events": {}}, {"events": {"swap": {}}}], "MintX") == []


# --- misc -------------------------------------------------------------------


def test_tool_schemas_are_wellformed():
    schemas = tool_schemas()
    assert len(schemas) == len(TOOLS)
    for schema in schemas:
        assert schema["name"] in TOOLS
        # Descriptions drive tool selection; a terse one is a bug.
        assert len(schema["description"]) > 80
        assert schema["input_schema"]["type"] == "object"
        for prop in schema["input_schema"].get("properties", {}).values():
            assert "description" in prop or "enum" in prop


def test_to_dict_is_json_serialisable():
    anomaly = Anomaly(
        direction=Direction.PUMP,
        severity=Severity.HIGH,
        start_ts=1,
        end_ts=2,
        price_start=1.0,
        price_end=2.0,
        pct_change=100.0,
        volume=5.0,
        volume_ratio=3.0,
        zscore=4.0,
    )
    payload = to_dict(anomaly)
    assert payload["direction"] == "pump"
    assert payload["severity"] == "high"
    json.dumps(payload)  # must not raise


def test_fingerprint_is_stable_within_a_bucket():
    def make(end_ts: int, pct: float) -> Anomaly:
        return Anomaly(Direction.DUMP, Severity.HIGH, end_ts - 300, end_ts,
                       1.0, 0.7, pct, 1.0, 3.0, -3.0)

    # Same 15-minute bucket and magnitude band -> same fingerprint (suppressed).
    assert anomaly_fingerprint("M", make(9_000, -31.0)) == anomaly_fingerprint("M", make(9_100, -34.0))
    # A later bucket re-alerts.
    assert anomaly_fingerprint("M", make(9_000, -31.0)) != anomaly_fingerprint("M", make(20_000, -31.0))
    # A materially bigger move re-alerts.
    assert anomaly_fingerprint("M", make(9_000, -31.0)) != anomaly_fingerprint("M", make(9_000, -75.0))


def test_error_text_survives_rich_markup():
    """A SourceError carries its source in square brackets, which Rich would
    otherwise parse as a style tag and swallow."""
    from rich.console import Console
    from rich.markup import escape as esc

    from hermes.http import SourceError

    exc = SourceError("dexscreener", "network error: 403 Forbidden")
    console = Console(file=__import__("io").StringIO(), width=100, no_color=True)
    console.print(f"[red]{esc(str(exc))}[/red]")
    output = console.file.getvalue()
    assert "[dexscreener]" in output
    assert "403 Forbidden" in output


def test_commented_out_yaml_list_falls_back_to_default(tmp_path: Path):
    """`tokens:` with every entry commented out parses as None in YAML. It must
    fall back to an empty list, not become None and break iteration."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "watch:\n"
        "  interval_seconds: 60\n"
        "  tokens:\n"
        "    # - SomeMint\n"
        "  wallets:\n"
    )
    config = load_config(str(config_file), env_file=str(tmp_path / "missing.env"))
    assert config.watch.tokens == []
    assert config.watch.wallets == []
    assert config.watch.interval_seconds == 60
    # Must be iterable without raising.
    assert list(config.watch.tokens) == []
