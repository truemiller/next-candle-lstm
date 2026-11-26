"""Run the frozen next-candle LSTM on locally supplied OHLCV."""

import csv
import re
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from .features import COLUMNS, FEATURE_COUNT, INTERVALS, candle_features, isoformat

ARTIFACT_SHA256 = "fe96b338f1c641807633d93b54089a7ec58b8cfd631e76a8a9bd458b7d48455e"
HIDDEN_SIZE = 32
SEEDS = (41, 42, 43)
LOOKBACK = 2
ACTION_THRESHOLD = 0.01
COMPARISON_LOOKBACK = 21
OFFSET_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})")
TENSOR_SHAPES = {
    "lstm.weight_ih_l0": (4 * HIDDEN_SIZE, FEATURE_COUNT),
    "lstm.weight_hh_l0": (4 * HIDDEN_SIZE, HIDDEN_SIZE),
    "lstm.bias_ih_l0": (4 * HIDDEN_SIZE,),
    "lstm.bias_hh_l0": (4 * HIDDEN_SIZE,),
    "head.1.weight": (1, HIDDEN_SIZE),
    "head.1.bias": (1,),
}


def load_ensemble():
    payload = Path(__file__).with_name("model.npz").read_bytes()
    if sha256(payload).hexdigest() != ARTIFACT_SHA256:
        raise ValueError("The bundled model checksum does not match.")
    expected = {"scaler_mean": (FEATURE_COUNT,), "scaler_std": (FEATURE_COUNT,)}
    expected.update({f"{seed}.{name}": shape for seed in SEEDS for name, shape in TENSOR_SHAPES.items()})
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        if len(archive.files) != len(expected) or set(archive.files) != set(expected):
            raise ValueError("The bundled model contains unexpected arrays.")
        arrays = {}
        for name, shape in expected.items():
            array = archive[name]
            if array.dtype != np.dtype("<f4") or array.shape != shape or not np.isfinite(array).all():
                raise ValueError("The bundled model contains an invalid tensor.")
            arrays[name] = array.astype(np.float32, copy=False)
    if (arrays["scaler_std"] <= 0).any():
        raise ValueError("The bundled model has an invalid scaler.")
    models = [tuple(arrays[f"{seed}.{name}"] for name in TENSOR_SHAPES) for seed in SEEDS]
    return models, arrays["scaler_mean"], arrays["scaler_std"]


def read_candles(path):
    """Read close times as UTC and OHLCV values from a local CSV."""
    times, candles = [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not {"available_at", *COLUMNS}.issubset(names):
            raise ValueError("CSV must contain unique available_at, open, high, low, close and volume headers.")
        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp_text = row["available_at"]
                if None in row or not timestamp_text or not OFFSET_TIMESTAMP.fullmatch(timestamp_text):
                    raise ValueError
                timestamp = datetime.fromisoformat(timestamp_text)
                times.append(timestamp.astimezone(UTC).replace(tzinfo=None))
                candles.append([float(row[name]) for name in COLUMNS])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid timestamp or candle value on CSV line {row_number}.") from None
    return np.array(times, dtype="datetime64[us]"), np.array(candles, dtype=np.float64).reshape(-1, len(COLUMNS))


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -88, 88)))


def run_lstm(windows, model):
    """Apply the original PyTorch input, forget, cell and output gate order."""
    input_weight, hidden_weight, input_bias, hidden_bias, head_weight, head_bias = model
    hidden = np.zeros((len(windows), HIDDEN_SIZE), dtype=np.float32)
    cell = np.zeros_like(hidden)
    for candle in windows.transpose(1, 0, 2):
        gates = (candle @ input_weight.T + input_bias) + (hidden @ hidden_weight.T + hidden_bias)
        input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1)
        cell = sigmoid(forget_gate) * cell + sigmoid(input_gate) * np.tanh(candidate)
        hidden = sigmoid(output_gate) * np.tanh(cell)
    return np.tanh((hidden @ head_weight.T + head_bias)[:, 0])


def score_windows(features, ends):
    models, mean, std = load_ensemble()
    values = np.clip((features - mean) / std, -8, 8)
    offsets = np.arange(LOOKBACK - 1, -1, -1)
    scores = []
    for start in range(0, len(ends), 4096):
        windows = values[ends[start:start + 4096, None] - offsets]
        scores.append(np.mean([run_lstm(windows, model) for model in models], axis=0, dtype=np.float64))
    return np.clip(np.concatenate(scores), -1, 1)


def forecast(timestamps, bars, interval="15m"):
    """Score the candle expected immediately after the latest completed one."""
    values, _ = candle_features(timestamps, bars, interval)
    if len(values) < LOOKBACK or not np.isfinite(values[-LOOKBACK:]).all():
        raise ValueError("Forecasting needs at least 57 contiguous completed candles at the end of the input.")
    score = float(score_windows(values, np.array([len(values) - 1]))[0])
    direction = "up" if score > 0 else "down" if score < 0 else "undecided"
    decision = timestamps[-1]
    return {
        "target_open_at": isoformat(decision),
        "target_close_at": isoformat(decision + np.timedelta64(INTERVALS[interval], "m")),
        "score": score,
        "direction": direction,
        "passes_score_threshold": abs(score) > ACTION_THRESHOLD,
    }


def evaluate(timestamps, bars, interval="15m"):
    """Replay the original comparison cohort on completed historical candles."""
    values, adjacent = candle_features(timestamps, bars, interval)
    finite = np.isfinite(values).all(axis=1)
    eligible = np.zeros(len(bars), dtype=bool)
    if len(bars) >= COMPARISON_LOOKBACK:
        eligible[COMPARISON_LOOKBACK - 1:] = np.lib.stride_tricks.sliding_window_view(
            finite, COMPARISON_LOOKBACK,
        ).all(axis=1)
    ends = np.flatnonzero(eligible[:-1] & adjacent)
    if not len(ends):
        raise ValueError("Evaluation needs a run of at least 77 contiguous completed candles.")
    scores = score_windows(values, ends)
    actual_directions = np.sign(bars[:, 3] - bars[:, 0])
    targets = actual_directions[ends + 1]
    correct = (scores != 0) & (np.sign(scores) == targets)
    active = np.abs(scores) > ACTION_THRESHOLD
    return {
        "first_target_open_at": isoformat(timestamps[ends[0]]),
        "last_target_open_at": isoformat(timestamps[ends[-1]]),
        "candles": len(ends),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "always_up_accuracy": float((targets == 1).mean()),
        "previous_candle_accuracy": float((actual_directions[ends] == targets).mean()),
        "above_threshold": int(active.sum()),
        "above_threshold_accuracy": float(correct[active].mean()) if active.any() else None,
    }
