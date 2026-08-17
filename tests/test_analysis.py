"""Tests for PnL accounting, hypothesis ranking, LP maths and wallet scoring."""

from __future__ import annotations

import pytest

from hermes.analysis.causality import _detect_buy_cluster, build_hypotheses
from hermes.analysis.lp import fee_apr_pct, impermanent_loss_pct
from hermes.analysis.wallet import compute_pnl, score_wallet
from hermes.models import (
    Anomaly,
    Direction,
    LiquidityEvent,
    Severity,
    Swap,
    TokenMeta,
    WalletReport,
)

MINT = "MintAddress1111111111111111111111111111111"
WALLET = "Wallet11111111111111111111111111111111111"


def swap(direction: str, tokens: float, usd: float, ts: int = 0, wallet: str = WALLET) -> Swap:
    return Swap(
        signature=f"sig{ts}{direction}{wallet[:4]}",
        ts=ts,
        wallet=wallet,
        token_mint=MINT,
        direction=direction,
        token_amount=tokens,
        quote_amount=usd,
        quote_mint="So11111111111111111111111111111111111111112",
        usd_value=usd,
    )


# --- PnL --------------------------------------------------------------------


def test_pnl_simple_round_trip():
    swaps = [swap("buy", 100, 1_000, ts=1), swap("sell", 100, 1_500, ts=2)]
    (result,) = compute_pnl(swaps)
    assert result.realized_pnl_usd == 500.0
    assert result.remaining_tokens == 0.0
    assert result.trades == 2


def test_pnl_partial_exit_uses_average_cost():
    # Buy 100 @ $10, buy 100 @ $20 -> average cost $15. Sell 100 @ $25 = +$1000.
    swaps = [
        swap("buy", 100, 1_000, ts=1),
        swap("buy", 100, 2_000, ts=2),
        swap("sell", 100, 2_500, ts=3),
    ]
    (result,) = compute_pnl(swaps)
    assert result.realized_pnl_usd == 1_000.0
    assert result.remaining_tokens == 100.0


def test_pnl_loss_is_negative():
    swaps = [swap("buy", 100, 5_000, ts=1), swap("sell", 100, 2_000, ts=2)]
    (result,) = compute_pnl(swaps)
    assert result.realized_pnl_usd == -3_000.0


def test_pnl_sell_without_prior_buy_counts_as_pure_proceeds():
    """Airdrops and transfers-in show up as sells with no cost basis. Counting
    the whole sale as profit is the honest reading of what we can see."""
    (result,) = compute_pnl([swap("sell", 500, 800, ts=1)])
    assert result.realized_pnl_usd == 800.0
    assert result.cost_usd == 0.0


def test_pnl_oversell_does_not_go_negative_on_position():
    swaps = [swap("buy", 50, 500, ts=1), swap("sell", 200, 2_000, ts=2)]
    (result,) = compute_pnl(swaps)
    assert result.remaining_tokens == 0.0
    assert result.realized_pnl_usd > 0


def test_pnl_groups_by_mint():
    other = swap("buy", 10, 100, ts=1)
    other.token_mint = "OtherMint1111111111111111111111111111111"
    results = compute_pnl([swap("buy", 100, 1_000, ts=1), other])
    assert len(results) == 2


# --- hypothesis ranking -----------------------------------------------------


def meta(liquidity: float = 100_000.0) -> TokenMeta:
    return TokenMeta(mint=MINT, symbol="TEST", liquidity_usd=liquidity, price_usd=1.0)


def dump_anomaly() -> Anomaly:
    return Anomaly(
        direction=Direction.DUMP,
        severity=Severity.HIGH,
        start_ts=1_000,
        end_ts=1_600,
        price_start=1.0,
        price_end=0.6,
        pct_change=-40.0,
        volume=50_000.0,
        volume_ratio=8.0,
        zscore=-3.5,
    )


def test_liquidity_removal_ranks_first():
    hypotheses = build_hypotheses(
        meta=meta(),
        anomaly=dump_anomaly(),
        swaps=[],
        liquidity_events=[
            LiquidityEvent("sigA", 1_100, WALLET, "remove", "Removed 500 SOL of liquidity")
        ],
        top_buyers=[],
        top_sellers=[],
        lore={},
        whale_pct_threshold=5.0,
    )
    assert "Liquidity removed" in hypotheses[0].label
    assert hypotheses[0].confidence >= 0.85
    assert WALLET in hypotheses[0].actors


def test_whale_sell_detected_relative_to_liquidity():
    hypotheses = build_hypotheses(
        meta=meta(liquidity=100_000.0),
        anomaly=dump_anomaly(),
        swaps=[],
        liquidity_events=[],
        top_buyers=[],
        # $30k net sell into a $100k pool = 30% of liquidity.
        top_sellers=[{"wallet": WALLET, "net_usd": -30_000.0, "swaps": 4}],
        lore={},
        whale_pct_threshold=5.0,
    )
    labels = [h.label for h in hypotheses]
    assert any("Single wallet" in label for label in labels)
    whale = next(h for h in hypotheses if "Single wallet" in h.label)
    assert "30.0% of" in whale.evidence[0]


def test_small_seller_below_threshold_is_not_a_whale():
    hypotheses = build_hypotheses(
        meta=meta(liquidity=1_000_000.0),
        anomaly=dump_anomaly(),
        swaps=[],
        liquidity_events=[],
        top_buyers=[],
        top_sellers=[{"wallet": WALLET, "net_usd": -1_000.0, "swaps": 1}],
        lore={},
        whale_pct_threshold=5.0,
    )
    assert not any("Single wallet" in h.label for h in hypotheses)


def test_no_evidence_yields_an_honest_non_answer():
    hypotheses = build_hypotheses(
        meta=meta(),
        anomaly=dump_anomaly(),
        swaps=[],
        liquidity_events=[],
        top_buyers=[],
        top_sellers=[],
        lore={},
        whale_pct_threshold=5.0,
    )
    assert len(hypotheses) == 1
    assert hypotheses[0].label == "No dominant cause identified"
    assert hypotheses[0].confidence <= 0.3
    assert "no swap data" in hypotheses[0].evidence[0]


def test_social_catalyst_included_when_posts_cluster():
    hypotheses = build_hypotheses(
        meta=meta(),
        anomaly=None,
        swaps=[],
        liquidity_events=[],
        top_buyers=[],
        top_sellers=[],
        lore={
            "available": True,
            "posts_in_window": 12,
            "top_posts": [{"author": "someone", "likes": 900, "text": "big news"}],
        },
        whale_pct_threshold=5.0,
    )
    assert any("Social" in h.label for h in hypotheses)


def test_hypotheses_sorted_by_confidence():
    hypotheses = build_hypotheses(
        meta=meta(),
        anomaly=dump_anomaly(),
        swaps=[],
        liquidity_events=[
            LiquidityEvent("sigA", 1_100, WALLET, "remove", "Removed liquidity")
        ],
        top_buyers=[],
        top_sellers=[{"wallet": WALLET, "net_usd": -20_000.0, "swaps": 3}],
        lore={"available": True, "posts_in_window": 9, "top_posts": [{}]},
        whale_pct_threshold=5.0,
    )
    confidences = [h.confidence for h in hypotheses]
    assert confidences == sorted(confidences, reverse=True)


# --- buy clustering ---------------------------------------------------------


def test_buy_cluster_detects_coordinated_entry():
    swaps = [
        swap("buy", 10, 100, ts=1_000 + i, wallet=f"Wallet{i}{'1'*36}") for i in range(8)
    ]
    cluster = _detect_buy_cluster(swaps)
    assert cluster is not None
    assert cluster["wallets"] == 8
    assert cluster["span_seconds"] <= 60


def test_buy_cluster_ignores_spread_out_buys():
    swaps = [
        swap("buy", 10, 100, ts=1_000 + i * 600, wallet=f"Wallet{i}{'1'*36}")
        for i in range(8)
    ]
    assert _detect_buy_cluster(swaps) is None


def test_buy_cluster_ignores_one_wallet_spamming():
    swaps = [swap("buy", 10, 100, ts=1_000 + i) for i in range(10)]
    assert _detect_buy_cluster(swaps) is None


# --- LP maths ---------------------------------------------------------------


def test_impermanent_loss_is_zero_when_price_unchanged():
    assert impermanent_loss_pct(1.0) == 0.0


def test_impermanent_loss_is_symmetric_in_ratio():
    # A 2x up and a 2x down cost an LP the same.
    assert impermanent_loss_pct(2.0) == impermanent_loss_pct(0.5)


def test_impermanent_loss_known_values():
    # Standard 50/50 AMM reference points.
    assert round(impermanent_loss_pct(1.25), 2) == -0.62
    assert round(impermanent_loss_pct(2.0), 2) == -5.72
    assert round(impermanent_loss_pct(4.0), 1) == -20.0


def test_impermanent_loss_grows_with_divergence():
    assert impermanent_loss_pct(5.0) < impermanent_loss_pct(2.0) < impermanent_loss_pct(1.1)


def test_fee_apr():
    # $100k volume/day on $1m TVL at 0.25% = $250/day = 9.125% APR.
    assert fee_apr_pct(100_000, 1_000_000, 0.0025) == pytest.approx(9.125, abs=0.01)


def test_fee_apr_none_without_liquidity():
    assert fee_apr_pct(100_000, 0, 0.0025) is None


# --- wallet scoring ---------------------------------------------------------


def test_strong_wallet_scores_high():
    report = WalletReport(
        address=WALLET,
        realized_pnl_usd=250_000,
        win_rate=78.0,
        trade_count=340,
        distinct_tokens=45,
        portfolio_value_usd=400_000,
    )
    score, labels = score_wallet(report)
    assert score >= 80
    assert "high win rate" in labels


def test_thin_sample_is_flagged():
    report = WalletReport(
        address=WALLET, realized_pnl_usd=50_000, win_rate=100.0, trade_count=4, distinct_tokens=1
    )
    _, labels = score_wallet(report)
    assert any("thin sample" in label for label in labels)


def test_losing_wallet_scores_low():
    report = WalletReport(
        address=WALLET, realized_pnl_usd=-20_000, win_rate=20.0, trade_count=80, distinct_tokens=12
    )
    score, labels = score_wallet(report)
    assert score <= 20
    assert "net loser" in labels


def test_score_is_bounded():
    for report in (
        WalletReport(address=WALLET, realized_pnl_usd=10**9, win_rate=100.0,
                     trade_count=10_000, distinct_tokens=500, portfolio_value_usd=10**9),
        WalletReport(address=WALLET, realized_pnl_usd=-(10**9), win_rate=0.0,
                     trade_count=10_000, distinct_tokens=1),
    ):
        score, _ = score_wallet(report)
        assert 0 <= score <= 100
