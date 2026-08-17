"""End-to-end tests with the network stubbed out.

These exercise the real wiring — DexScreener parsing, SPL mint decoding, holder
resolution, risk scoring, causality — by swapping `HttpClient.request_json` for a
fixture router. Everything above the HTTP boundary is the production code path.
"""

from __future__ import annotations

import base64
import struct
import time
from typing import Any

import pytest

from hermes.analysis import analyse_pool, analyse_token, analyse_wallet, explain_move
from hermes.config import Config, WatchConfig
from hermes.context import Hermes
from hermes.models import SOL_MINT, Severity

MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263"
PAIR = "8sLbNZoA1cfnvMJLPfp98ZLAnFSYCFApfJKMbiXNLwxj"
WHALE = "WhaleWallet11111111111111111111111111111111"
DEV = "DevWallet1111111111111111111111111111111111"

AUTHORITY = base64.b64decode("BqfVFMJ8ArfF0aUqLL7dhH9hkVpgAqTBHkznLGZbEXA=")


def mint_account_b64(*, mint_authority: bool, freeze_authority: bool, supply: int = 10**15) -> str:
    """Build a real 82-byte SPL Mint account so the decoder is genuinely tested."""
    raw = struct.pack(
        "<I32sQBBI32s",
        1 if mint_authority else 0,
        AUTHORITY if mint_authority else bytes(32),
        supply,
        5,       # decimals
        1,       # initialized
        1 if freeze_authority else 0,
        AUTHORITY if freeze_authority else bytes(32),
    )
    return base64.b64encode(raw).decode()


def dexscreener_pair(**overrides: Any) -> dict[str, Any]:
    pair = {
        "chainId": "solana",
        "dexId": "raydium",
        "pairAddress": PAIR,
        "baseToken": {"address": MINT, "symbol": "TESTBONK", "name": "Test Bonk"},
        "quoteToken": {"address": SOL_MINT, "symbol": "SOL"},
        "priceUsd": "0.000025",
        "liquidity": {"usd": 120_000.0},
        "volume": {"h24": 450_000.0},
        "priceChange": {"m5": -12.0, "h1": -35.0, "h24": -41.0},
        "marketCap": 1_800_000.0,
        "fdv": 2_500_000.0,
        "txns": {"h24": {"buys": 900, "sells": 1_400}},
        "pairCreatedAt": int((time.time() - 86_400 * 30) * 1000),
        "info": {
            "socials": [{"type": "twitter", "url": "https://x.com/testbonk"}],
            "websites": [{"url": "https://testbonk.example"}],
        },
    }
    pair.update(overrides)
    return pair


def helius_swap(
    wallet: str, *, buying: bool, tokens: float, sol: float, ts: int
) -> dict[str, Any]:
    leg = {
        "userAccount": wallet,
        "mint": MINT,
        "rawTokenAmount": {"tokenAmount": str(int(tokens * 10**5)), "decimals": 5},
    }
    swap: dict[str, Any] = {"innerSwaps": []}
    lamports = str(int(sol * 1e9))
    if buying:
        swap["nativeInput"] = {"account": wallet, "amount": lamports}
        swap["tokenOutputs"] = [leg]
        swap["tokenInputs"] = []
    else:
        swap["nativeOutput"] = {"account": wallet, "amount": lamports}
        swap["tokenInputs"] = [leg]
        swap["tokenOutputs"] = []
    return {
        "signature": f"sig-{wallet[:6]}-{ts}",
        "timestamp": ts,
        "feePayer": wallet,
        "type": "SWAP",
        "events": {"swap": swap},
    }


class FakeRouter:
    """Routes requests to fixtures and records what was called."""

    def __init__(self, *, mint_authority=False, freeze_authority=False, transactions=None):
        self.mint_authority = mint_authority
        self.freeze_authority = freeze_authority
        self.transactions = transactions or []
        self.calls: list[str] = []

    async def __call__(
        self, method: str, url: str, *, source: str, params=None, json_body=None, **kwargs
    ) -> Any:
        self.calls.append(f"{source}:{(json_body or {}).get('method') or url.split('/')[-1]}")

        if "dexscreener" in url and "token-pairs" in url:
            return [dexscreener_pair()]
        if "dexscreener" in url and "/pairs/" in url:
            return {"pairs": [dexscreener_pair()]}
        if "dexscreener" in url and "search" in url:
            return {"pairs": [dexscreener_pair()]}

        if "price/v3" in url:
            ids = (params or {}).get("ids", "")
            prices = {SOL_MINT: {"usdPrice": 200.0}, MINT: {"usdPrice": 0.000025}}
            return {k: v for k, v in prices.items() if k in ids}
        if "quote" in url:
            return {"outAmount": "930000000", "priceImpactPct": "0.068", "routePlan": [{}, {}]}

        if "helius" in url and "transactions" in url:
            # Real pagination: page 1 has the data, later pages are empty.
            if (params or {}).get("before"):
                return []
            return self.transactions

        rpc_method = (json_body or {}).get("method")
        if rpc_method == "getAccountInfo":
            address = json_body["params"][0]
            encoding = json_body["params"][1].get("encoding")
            if encoding == "jsonParsed":
                owner = WHALE if address.endswith("A") else DEV
                return {
                    "result": {
                        "value": {"data": {"parsed": {"info": {"owner": owner}}}}
                    }
                }
            return {
                "result": {
                    "value": {
                        "data": [
                            mint_account_b64(
                                mint_authority=self.mint_authority,
                                freeze_authority=self.freeze_authority,
                            ),
                            "base64",
                        ]
                    }
                }
            }
        if rpc_method == "getTokenSupply":
            return {"result": {"value": {"uiAmount": 10_000_000_000.0, "decimals": 5}}}
        if rpc_method == "getTokenLargestAccounts":
            return {
                "result": {
                    "value": [
                        {"address": "TokenAccountA", "uiAmount": 3_500_000_000.0},
                        {"address": "TokenAccountB", "uiAmount": 800_000_000.0},
                    ]
                }
            }
        if rpc_method == "getBalance":
            return {"result": {"value": 12_500_000_000}}
        if rpc_method == "getTokenAccountsByOwner":
            # Only the classic token program holds this mint.
            program = json_body["params"][1].get("programId")
            if program != "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA":
                return {"result": {"value": []}}
            return {
                "result": {
                    "value": [
                        {
                            "account": {
                                "data": {
                                    "parsed": {
                                        "info": {
                                            "mint": MINT,
                                            "tokenAmount": {"uiAmount": 40_000_000.0, "decimals": 5},
                                        }
                                    }
                                }
                            }
                        }
                    ]
                }
            }

        if "gmgn" in url:
            return {"code": 429, "msg": "cloudflare challenge"}
        if "api.x.com" in url:
            return {"data": [], "includes": {}}

        raise AssertionError(f"unstubbed request: {method} {url}")


@pytest.fixture()
def make_hermes(monkeypatch: pytest.MonkeyPatch, tmp_path):
    def build(router: FakeRouter, **config_overrides: Any) -> Hermes:
        config = Config(
            db_path=str(tmp_path / "test.db"),
            cache_ttl_seconds=0,
            watch=WatchConfig(),
            **config_overrides,
        )
        hermes = Hermes(config)
        monkeypatch.setattr(hermes.http, "request_json", router)
        return hermes

    return build


# --- token analysis ---------------------------------------------------------


async def test_token_report_clean_token(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        report = await analyse_token(hermes, "TESTBONK")

    assert report.meta.symbol == "TESTBONK"
    assert report.meta.liquidity_usd == 120_000.0
    assert report.meta.socials["twitter"] == "https://x.com/testbonk"
    assert report.authority is not None
    assert report.authority.can_mint_more is False
    assert report.authority.decimals == 5

    codes = {f.code for f in report.risk_flags}
    assert "mint_authority_live" not in codes
    # Top holder is 35% of supply, so concentration must be flagged.
    assert "single_whale" in codes
    assert report.risk_score > 0


async def test_token_report_flags_live_authorities(make_hermes):
    router = FakeRouter(mint_authority=True, freeze_authority=True)
    async with make_hermes(router) as hermes:
        report = await analyse_token(hermes, MINT)

    codes = {f.code for f in report.risk_flags}
    assert "mint_authority_live" in codes
    assert "freeze_authority_live" in codes
    assert report.risk_score >= 55
    critical = [f for f in report.risk_flags if f.severity is Severity.CRITICAL]
    assert critical and "Supply can be inflated" in critical[0].detail


async def test_token_report_resolves_holder_owners(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        report = await analyse_token(hermes, MINT)

    # Token accounts must be resolved to their owning wallets, not reported raw.
    assert report.top_holders
    assert report.top_holders[0].address in {WHALE, DEV}
    assert report.top_holders[0].pct_of_supply == 35.0
    assert report.concentration_pct == 43.0  # 35 + 8


async def test_quick_mode_skips_holder_lookup(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        report = await analyse_token(hermes, MINT, deep=False)

    assert report.top_holders == []
    assert not any("getTokenLargestAccounts" in c for c in router.calls)


# --- causality --------------------------------------------------------------


async def test_explain_move_identifies_whale_seller(make_hermes):
    now = int(time.time())
    transactions = [
        # Whale dumps 4 SOL-worth chunks: 20 SOL total = $4,000.
        helius_swap(WHALE, buying=False, tokens=50_000_000, sol=20.0, ts=now - 600),
        helius_swap(DEV, buying=False, tokens=10_000_000, sol=4.0, ts=now - 500),
        helius_swap("Buyer1111111111111111111111111111111111111", buying=True,
                    tokens=2_000_000, sol=0.8, ts=now - 400),
    ]
    router = FakeRouter(transactions=transactions)

    async with make_hermes(router, helius_api_key="test-key") as hermes:
        # Seed price history so an anomaly is detectable without GMGN candles.
        for i in range(30):
            hermes.db.record_price(MINT, 0.00005 * (1 - i * 0.002), ts=now - (30 - i) * 300)
        for i in range(4):
            hermes.db.record_price(MINT, 0.00005 * (0.65 ** (i + 1)), ts=now - (4 - i) * 300)

        report = await explain_move(hermes, MINT, hours=6)

    assert report.mint == MINT
    # Whale sold 20 SOL at $200 = $4,000 of a $120k pool.
    assert report.net_flows[WHALE] == pytest.approx(-4_000.0, rel=0.01)
    assert report.top_sellers[0]["wallet"] == WHALE
    assert report.top_buyers[0]["wallet"].startswith("Buyer")
    assert report.hypotheses


async def test_explain_move_without_helius_is_honest(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:  # no helius key
        report = await explain_move(hermes, MINT, hours=6)

    assert report.top_sellers == []
    assert report.hypotheses[0].label == "No dominant cause identified"
    assert "Helius key missing" in report.hypotheses[0].evidence[0]


async def test_explain_move_prices_swaps_in_usd(make_hermes):
    now = int(time.time())
    router = FakeRouter(
        transactions=[helius_swap(WHALE, buying=True, tokens=1_000_000, sol=5.0, ts=now - 120)]
    )
    async with make_hermes(router, helius_api_key="test-key") as hermes:
        report = await explain_move(hermes, MINT, hours=2)

    # 5 SOL at the stubbed $200 price.
    assert report.net_flows[WHALE] == pytest.approx(1_000.0)


# --- wallet -----------------------------------------------------------------


async def test_wallet_report_values_holdings(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        report = await analyse_wallet(hermes, WHALE)

    assert report.sol_balance == pytest.approx(12.5)
    # 12.5 SOL * $200 + 40m tokens * $0.000025 = $2500 + $1000.
    assert report.portfolio_value_usd == pytest.approx(3_500.0, rel=0.01)
    assert report.positions[0].symbol == "SOL"
    assert any("HELIUS_API_KEY not set" in note for note in report.notes)


async def test_wallet_report_computes_pnl_with_helius(make_hermes):
    now = int(time.time())
    router = FakeRouter(
        transactions=[
            helius_swap(WHALE, buying=True, tokens=10_000_000, sol=5.0, ts=now - 7_200),
            helius_swap(WHALE, buying=False, tokens=10_000_000, sol=9.0, ts=now - 3_600),
        ]
    )
    async with make_hermes(router, helius_api_key="test-key") as hermes:
        report = await analyse_wallet(hermes, WHALE)

    # Bought for 5 SOL ($1,000), sold for 9 SOL ($1,800) -> +$800.
    assert report.realized_pnl_usd == pytest.approx(800.0, rel=0.01)
    assert report.trade_count == 2
    assert report.win_rate == 100.0
    assert report.pnl[0].symbol == "TESTBONK"


# --- LP ---------------------------------------------------------------------


async def test_pool_metrics_flags_il_exceeding_fees(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        metrics = await analyse_pool(hermes, MINT)

    assert metrics.dex == "raydium"
    assert metrics.fee_rate == 0.0025          # raydium default
    # $450k volume * 0.25% / $120k TVL * 365 = ~342% APR.
    assert metrics.fee_apr_pct == pytest.approx(342.2, rel=0.02)
    assert metrics.volume_to_tvl == pytest.approx(3.75, rel=0.01)
    # A -41% day is severe IL; the warning must fire.
    assert metrics.est_impermanent_loss_pct is not None
    assert metrics.est_impermanent_loss_pct < -2
    assert any("impermanent loss" in w for w in metrics.warnings)
    assert metrics.price_volatility_24h_pct == 41.0


async def test_pool_metrics_respects_explicit_fee_tier(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        default = await analyse_pool(hermes, MINT)
        custom = await analyse_pool(hermes, MINT, fee_rate=0.01)

    assert custom.fee_rate == 0.01
    assert custom.fee_apr_pct > default.fee_apr_pct


# --- degradation ------------------------------------------------------------


async def test_gmgn_failure_does_not_break_analysis(make_hermes):
    """GMGN returning a Cloudflare error must degrade to a note, not an exception."""
    router = FakeRouter()
    async with make_hermes(router, enable_gmgn=True) as hermes:
        report = await analyse_token(hermes, MINT)

    assert report.meta.symbol == "TESTBONK"
    assert any("GMGN unavailable" in note for note in report.notes)


async def test_capabilities_reflect_missing_keys(make_hermes):
    router = FakeRouter()
    async with make_hermes(router) as hermes:
        caps = hermes.capabilities()

    assert caps["prices_and_pairs"] is True
    assert caps["swap_forensics"] is False
    # The default backend is a self-hosted Hermes endpoint, which needs no key.
    assert caps["agent"] is True


async def test_claude_backend_without_key_reports_unavailable(make_hermes):

    from hermes.config import AgentConfig

    router = FakeRouter()
    async with make_hermes(router, agent=AgentConfig(backend="claude")) as hermes:
        available, reason = hermes.agent_available()

    assert available is False
    assert reason == "ANTHROPIC_API_KEY"


# --- regressions ------------------------------------------------------------


async def test_duplicate_transactions_across_pages_are_not_double_counted(make_hermes):
    """A paginating source that re-serves the same transaction must not inflate
    net flows — those figures are what a verdict rests on."""
    now = int(time.time())
    duplicated = helius_swap(WHALE, buying=False, tokens=50_000_000, sol=20.0, ts=now - 600)

    class RepeatingRouter(FakeRouter):
        async def __call__(self, method, url, *, source, params=None, json_body=None, **kwargs):
            if "helius" in url and "transactions" in url:
                return [duplicated]  # every page returns the same tx
            return await super().__call__(
                method, url, source=source, params=params, json_body=json_body, **kwargs
            )

    async with make_hermes(RepeatingRouter(), helius_api_key="test-key") as hermes:
        report = await explain_move(hermes, MINT, hours=6)

    # 20 SOL at $200 counted exactly once.
    assert report.net_flows[WHALE] == pytest.approx(-4_000.0)


async def test_multiple_token_accounts_for_one_mint_are_aggregated(make_hermes):
    """Wallets routinely hold several token accounts for the same mint; the
    report should show one position, not the same token three times."""

    class MultiAccountRouter(FakeRouter):
        async def __call__(self, method, url, *, source, params=None, json_body=None, **kwargs):
            if (json_body or {}).get("method") == "getTokenAccountsByOwner":
                program = json_body["params"][1].get("programId")
                if program != "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA":
                    return {"result": {"value": []}}
                account = {
                    "account": {
                        "data": {
                            "parsed": {
                                "info": {
                                    "mint": MINT,
                                    "tokenAmount": {"uiAmount": 20_000_000.0, "decimals": 5},
                                }
                            }
                        }
                    }
                }
                return {"result": {"value": [account, account]}}
            return await super().__call__(
                method, url, source=source, params=params, json_body=json_body, **kwargs
            )

    async with make_hermes(MultiAccountRouter()) as hermes:
        report = await analyse_wallet(hermes, WHALE)

    token_positions = [p for p in report.positions if p.mint == MINT]
    assert len(token_positions) == 1
    assert token_positions[0].amount == 40_000_000.0
