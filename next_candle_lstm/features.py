"""Causal OHLCV features from the frozen v4 training contract."""

from datetime import UTC, datetime
from itertools import combinations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

COLUMNS = ("open", "high", "low", "close", "volume")
INTERVALS = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}
FREQUENCY_WINDOW = 28
FEATURE_COUNT = 36


def isoformat(timestamp):
    return timestamp.astype("datetime64[us]").astype(datetime).replace(tzinfo=UTC).isoformat()


def candle_features(timestamps, bars, interval):
    """Build the 36 frozen features in scaler order, resetting at every gap."""
    if (timestamps.ndim != 1 or timestamps.dtype.kind != "M" or np.isnat(timestamps).any()
            or bars.shape != (len(timestamps), len(COLUMNS))):
        raise ValueError("Supply one valid availability time for each OHLCV row.")
    step = np.timedelta64(INTERVALS[interval], "m")
    prices = bars[:, :4]
    if not len(bars) or not np.isfinite(bars).all() or (prices <= 0).any() or (bars[:, 4] < 0).any():
        raise ValueError("Supply finite positive prices and nonnegative volume.")
    if (prices[:, 1] < prices.max(axis=1)).any() or (prices[:, 2] > prices.min(axis=1)).any():
        raise ValueError("Check candle geometry. High and low must contain all four prices.")

    differences = np.diff(timestamps)
    if (differences <= np.timedelta64(0, "us")).any():
        raise ValueError("Supply candles with unique ascending availability times.")
    origin = np.datetime64("1970-01-05" if interval == "1w" else "1970-01-01")
    if ((timestamps - origin) % step != np.timedelta64(0, "us")).any():
        raise ValueError("Candle times must align with the declared interval.")

    features = np.empty((len(bars), FEATURE_COUNT), dtype=np.float32)
    adjacent = differences == step
    boundaries = [0, *(np.flatnonzero(~adjacent) + 1), len(bars)]
    for start, end in zip(boundaries, boundaries[1:]):
        features[start:end, :12] = rolling_features(bars[start:end])

    geometry = geometry_features(bars)
    features[:, 12:-1] = geometry
    features[:, -1] = np.log1p(INTERVALS[interval])
    if np.isinf(features).any():
        raise ValueError("Candle features overflowed.")
    return features, adjacent


def rolling_stat(values, window, statistic):
    result = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) >= window:
        result[window - 1:] = statistic(sliding_window_view(values, window), axis=1)
    return result


def lag(values, count=1):
    result = np.full(len(values), np.nan, dtype=np.float64)
    result[count:] = values[:-count]
    return result


def rolling_features(bars):
    open_, high, low, close, volume = bars.T
    previous_close = lag(close)
    close_return = np.log(close / previous_close)
    body = np.log(close / open_)
    log_volume = np.log1p(volume)
    down = (open_ > close).astype(np.float64)
    bias = 2 * rolling_stat(down, FREQUENCY_WINDOW, np.mean) - 1
    return np.column_stack((
        np.log(open_ / previous_close),
        np.log(high / low),
        np.log(high / np.maximum(open_, close)),
        np.log(np.minimum(open_, close) / low),
        log_volume - lag(log_volume),
        log_volume - rolling_stat(log_volume, 20, np.mean),
        rolling_stat(close_return, 20, np.std),
        close_return - rolling_stat(lag(close_return), FREQUENCY_WINDOW, np.mean),
        body - rolling_stat(lag(body), FREQUENCY_WINDOW, np.mean),
        bias,
        bias - lag(bias, FREQUENCY_WINDOW),
        down - lag(down),
    ))


def geometry_features(bars):
    prices = bars[:, :4]
    open_, high, low, _, volume = bars.T
    width = high - low
    features = [
        np.divide(100 * (price - low), width, out=np.zeros(len(bars)), where=width > 0)
        for price in prices.T
    ]
    for first, second in combinations(prices.T, 2):
        gap = 100 * np.abs(first - second) / open_
        ratio = np.divide(volume, gap, out=np.zeros(len(bars)), where=gap > 0)
        features.extend((gap, np.log1p(ratio), gap == 0))
    return np.column_stack([*features, width == 0])
