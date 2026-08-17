"""Pump/dump detection over OHLCV candles.

Pure functions, no I/O — this is the piece that decides *when* something worth
explaining happened, and it needs to be testable without hitting an API.

Method: for each candle, compute the return over a rolling window and score it
against the recent distribution of returns. A move counts as an anomaly when it
clears an absolute percentage floor AND is statistically unusual for this token.
The absolute floor matters because a low-float memecoin's "normal" volatility
would otherwise swallow every genuine event.
"""

from __future__ import annotations

import statistics
from typing import Sequence

from ..config import Thresholds
from ..models import Anomaly, Candle, Direction, Severity


def _median(values: Sequence[float]) -> float:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else 0.0


def _zscore(value: float, population: Sequence[float]) -> float:
    sample = [v for v in population if v is not None]
    if len(sample) < 3:
        return 0.0
    mean = statistics.fmean(sample)
    try:
        stdev = statistics.stdev(sample)
    except statistics.StatisticsError:
        return 0.0
    if stdev == 0:
        return 0.0
    return (value - mean) / stdev


def _severity(pct_change: float, volume_ratio: float, zscore: float) -> Severity:
    magnitude = abs(pct_change)
    score = 0
    for threshold, points in ((100, 3), (50, 2), (25, 1)):
        if magnitude >= threshold:
            score += points
            break
    for threshold, points in ((10, 2), (5, 1)):
        if volume_ratio >= threshold:
            score += points
            break
    if abs(zscore) >= 4:
        score += 2
    elif abs(zscore) >= 3:
        score += 1

    if score >= 5:
        return Severity.CRITICAL
    if score >= 3:
        return Severity.HIGH
    if score >= 2:
        return Severity.MEDIUM
    return Severity.LOW


def detect_anomalies(
    candles: Sequence[Candle],
    thresholds: Thresholds,
    *,
    window: int = 3,
    lookback: int = 30,
) -> list[Anomaly]:
    """Find every pump/dump window in a candle series.

    `window`  - how many candles a move is measured across.
    `lookback`- how many prior windows define "normal" for this token.
    """
    if len(candles) < window + 2:
        return []

    ordered = sorted(candles, key=lambda c: c.ts)
    returns: list[float] = []
    anomalies: list[Anomaly] = []

    for i in range(window, len(ordered)):
        start = ordered[i - window]
        end = ordered[i]
        if start.open <= 0:
            returns.append(0.0)
            continue

        pct_change = (end.close - start.open) / start.open * 100
        history = returns[-lookback:]
        window_volume = sum(c.volume for c in ordered[i - window + 1 : i + 1])
        past_volumes = [c.volume for c in ordered[max(0, i - lookback) : i - window + 1]]
        median_volume = _median(past_volumes)
        volume_ratio = (window_volume / median_volume) if median_volume > 0 else 0.0
        z = _zscore(pct_change, history)
        returns.append(pct_change)

        is_pump = pct_change >= thresholds.pump_pct
        is_dump = pct_change <= thresholds.dump_pct
        if not (is_pump or is_dump):
            continue

        # Statistical confirmation: either the move is an outlier for this
        # token, or volume genuinely spiked. One of the two must hold.
        confirmed = abs(z) >= thresholds.zscore or volume_ratio >= thresholds.volume_spike_ratio
        if not confirmed:
            continue

        anomalies.append(
            Anomaly(
                direction=Direction.PUMP if is_pump else Direction.DUMP,
                severity=_severity(pct_change, volume_ratio, z),
                start_ts=start.ts,
                end_ts=end.ts,
                price_start=start.open,
                price_end=end.close,
                pct_change=round(pct_change, 2),
                volume=round(window_volume, 2),
                volume_ratio=round(volume_ratio, 2),
                zscore=round(z, 2),
            )
        )

    return _merge_overlapping(anomalies)


def _merge_overlapping(anomalies: list[Anomaly]) -> list[Anomaly]:
    """Consecutive candles in one move produce several overlapping detections;
    keep the widest span per contiguous run and the strongest reading."""
    if not anomalies:
        return []

    merged: list[Anomaly] = []
    current = anomalies[0]
    for nxt in anomalies[1:]:
        overlaps = nxt.start_ts <= current.end_ts and nxt.direction == current.direction
        if overlaps:
            keep_end = max(current.end_ts, nxt.end_ts)
            stronger = max(current, nxt, key=lambda a: abs(a.pct_change))
            current = Anomaly(
                direction=current.direction,
                severity=max(
                    (current.severity, nxt.severity),
                    key=lambda s: list(Severity).index(s),
                ),
                start_ts=min(current.start_ts, nxt.start_ts),
                end_ts=keep_end,
                price_start=current.price_start,
                price_end=nxt.price_end if nxt.end_ts >= current.end_ts else current.price_end,
                pct_change=stronger.pct_change,
                volume=round(current.volume + nxt.volume, 2),
                volume_ratio=max(current.volume_ratio, nxt.volume_ratio),
                zscore=stronger.zscore,
            )
        else:
            merged.append(current)
            current = nxt
    merged.append(current)
    return merged


def latest_anomaly(
    candles: Sequence[Candle], thresholds: Thresholds, **kwargs: object
) -> Anomaly | None:
    found = detect_anomalies(candles, thresholds, **kwargs)  # type: ignore[arg-type]
    return found[-1] if found else None


def candles_from_snapshots(rows: Sequence[dict]) -> list[Candle]:
    """Build candles from our own price_snapshots table.

    Each poll is one point, so open==high==low==close. Crude, but it means the
    watch daemon can detect moves even when no candle API is reachable.
    """
    candles: list[Candle] = []
    for row in rows:
        price = row.get("price_usd")
        if price is None:
            continue
        candles.append(
            Candle(
                ts=int(row["ts"]),
                open=float(price),
                high=float(price),
                low=float(price),
                close=float(price),
                volume=float(row.get("volume_24h_usd") or 0.0),
            )
        )
    return candles
