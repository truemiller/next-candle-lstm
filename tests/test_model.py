import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from next_candle_lstm import evaluate, forecast, load_ensemble, read_candles

REFERENCE_SCORE = 0.07409901668628056  # Score from the source PyTorch checkpoint on these candles.


def synthetic_candles(count=110):
    index = np.arange(count)
    times = np.datetime64("2025-01-01T00:00:00", "us") + index * np.timedelta64(15, "m")
    open_ = 140 + index * .03 + np.sin(index * .21) * .13
    close = open_ + np.cos(index * .67) * .12
    high = np.maximum(open_, close) + .045 + (index % 4) * .01
    low = np.minimum(open_, close) - .04 - (index % 3) * .01
    volume = 90 + index % 17 * 5
    return times, np.column_stack((open_, high, low, close, volume))


class ForecastTests(unittest.TestCase):
    def test_frozen_model_forecasts_next_window(self):
        times, bars = synthetic_candles()
        result = forecast(times, bars)
        self.assertEqual(result["target_open_at"], "2025-01-02T03:15:00+00:00")
        self.assertEqual(result["target_close_at"], "2025-01-02T03:30:00+00:00")
        self.assertAlmostEqual(result["score"], REFERENCE_SCORE, places=6)

    def test_warmup_restarts_at_a_gap(self):
        times, bars = synthetic_candles()
        with self.assertRaisesRegex(ValueError, "57 contiguous"):
            forecast(times[-56:], bars[-56:])
        time_with_gap = times.copy()
        time_with_gap[-56:] += np.timedelta64(15, "m")
        with self.assertRaisesRegex(ValueError, "57 contiguous"):
            forecast(time_with_gap, bars)
        self.assertEqual(evaluate(times, bars)["candles"], 34)
        self.assertEqual(evaluate(times[:-1], bars[:-1])["candles"], 33)
        with self.assertRaisesRegex(ValueError, "77 contiguous"):
            evaluate(time_with_gap, bars)

    def test_rejects_bad_timestamp_and_geometry(self):
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "candles.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["available_at", "open", "high", "low", "close", "volume"])
                writer.writerow(["2025-01-01T00:00:00", 100, 102, 99, 101, 20])
            with self.assertRaisesRegex(ValueError, "line 2"):
                read_candles(csv_path)
        times, bars = synthetic_candles()
        bars[0, 1] = bars[0, 2] - 1
        with self.assertRaisesRegex(ValueError, "geometry"):
            forecast(times, bars)

    def test_validates_model_checksum_before_loading(self):
        with patch("next_candle_lstm.ARTIFACT_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_ensemble()
