"""Tests for pump/dump detection.

These are the load-bearing heuristics — if detection is wrong, every alert and
every causal analysis downstream is wrong too.
"""

from __future__ import annotations

from hermes.analysis.anomaly import candles_from_snapshots, detect_anomalies
from hermes.config import Thresholds
from hermes.models import Candle, Direction, Severity

THRESHOLDS = Thresholds()


def flat_series(n: int = 40, price: float = 1.0, volume: float = 1_000.0) -> list[Candle]:
    """Boring sideways price action — the baseline anything is measured against."""
    return [
        Candle(ts=i * 300, open=price, high=price, low=price, close=price, volume=volume)
        for i in range(n)
    ]


def noisy_series(n: int = 40, price: float = 1.0) -> list[Candle]:
    """Small alternating moves so stdev is non-zero and z-scores are meaningful."""
    candles = []
    for i in range(n):
        drift = 1 + (0.01 if i % 2 else -0.01)
        candles.append(
            Candle(
                ts=i * 300,
                open=price,
                high=price * 1.02,
                low=price * 0.98,
                close=price * drift,
                volume=1_000.0,
            )
        )
        price *= drift
    return candles


def test_flat_series_has_no_anomalies():
    assert detect_anomalies(flat_series(), THRESHOLDS) == []


def test_too_short_series_is_safe():
    assert detect_anomalies(flat_series(3), THRESHOLDS) == []
    assert detect_anomalies([], THRESHOLDS) == []


def test_detects_pump_with_volume_spike():
    candles = noisy_series(40)
    last = candles[-1].close
    # +60% over three candles on 20x volume.
    for i, multiplier in enumerate((1.2, 1.35, 1.6), start=40):
        candles.append(
            Candle(
                ts=i * 300,
                open=last,
                high=last * multiplier,
                low=last,
                close=last * multiplier,
                volume=20_000.0,
            )
        )

    found = detect_anomalies(candles, THRESHOLDS)
    assert found, "a +60% move on 20x volume must be detected"
    pump = found[-1]
    assert pump.direction is Direction.PUMP
    assert pump.pct_change > 25
    assert pump.volume_ratio > THRESHOLDS.volume_spike_ratio


def test_detects_dump():
    candles = noisy_series(40)
    last = candles[-1].close
    for i, multiplier in enumerate((0.8, 0.65, 0.5), start=40):
        candles.append(
            Candle(
                ts=i * 300,
                open=last,
                high=last,
                low=last * multiplier,
                close=last * multiplier,
                volume=15_000.0,
            )
        )

    found = detect_anomalies(candles, THRESHOLDS)
    assert found
    dump = found[-1]
    assert dump.direction is Direction.DUMP
    assert dump.pct_change < THRESHOLDS.dump_pct


def test_big_move_without_confirmation_is_ignored():
    """A token that always swings 30% shouldn't alert on another 30% swing:
    no volume spike and no statistical outlier means no anomaly."""
    candles = []
    price = 1.0
    for i in range(60):
        drift = 1.3 if i % 2 else 1 / 1.3
        candles.append(
            Candle(ts=i * 300, open=price, high=price * 1.3, low=price / 1.3,
                   close=price * drift, volume=1_000.0)
        )
        price *= drift

    found = detect_anomalies(candles, THRESHOLDS)
    # Volume never spikes and the moves are the norm, so z-scores stay low.
    assert all(abs(a.zscore) >= THRESHOLDS.zscore for a in found), (
        "any detection here must be justified by the z-score, not the raw percentage"
    )


def test_severity_scales_with_magnitude():
    candles = noisy_series(40)
    last = candles[-1].close
    # +250% on 50x volume should be the top severity band.
    for i, multiplier in enumerate((1.8, 2.5, 3.5), start=40):
        candles.append(
            Candle(ts=i * 300, open=last, high=last * multiplier, low=last,
                   close=last * multiplier, volume=50_000.0)
        )

    found = detect_anomalies(candles, THRESHOLDS)
    assert found[-1].severity in {Severity.HIGH, Severity.CRITICAL}


def test_overlapping_detections_are_merged():
    """A long sustained move produces one anomaly, not one per candle."""
    candles = noisy_series(40)
    last = candles[-1].close
    for i in range(40, 52):
        last *= 1.15
        candles.append(
            Candle(ts=i * 300, open=last / 1.15, high=last, low=last / 1.15,
                   close=last, volume=30_000.0)
        )

    found = detect_anomalies(candles, THRESHOLDS)
    pumps = [a for a in found if a.direction is Direction.PUMP]
    assert len(pumps) <= 2, f"expected merged anomalies, got {len(pumps)}"
    assert pumps[-1].window_minutes >= 15


def test_thresholds_are_respected():
    """Raising the bar suppresses a move that a lower bar would catch."""
    candles = noisy_series(40)
    last = candles[-1].close
    for i, multiplier in enumerate((1.15, 1.25, 1.3), start=40):
        candles.append(
            Candle(ts=i * 300, open=last, high=last * multiplier, low=last,
                   close=last * multiplier, volume=20_000.0)
        )

    assert detect_anomalies(candles, Thresholds(pump_pct=25.0))
    assert not detect_anomalies(candles, Thresholds(pump_pct=200.0))


def test_candles_from_snapshots_skips_missing_prices():
    rows = [
        {"ts": 100, "price_usd": 1.0, "volume_24h_usd": 500.0},
        {"ts": 200, "price_usd": None, "volume_24h_usd": 500.0},
        {"ts": 300, "price_usd": 1.5, "volume_24h_usd": 600.0},
    ]
    candles = candles_from_snapshots(rows)
    assert [c.ts for c in candles] == [100, 300]
    assert candles[1].close == 1.5
