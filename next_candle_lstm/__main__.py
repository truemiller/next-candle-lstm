"""Command line interface for local CSV inference and evaluation."""

import argparse
import csv
import json
from pathlib import Path

from . import evaluate, forecast, read_candles
from .features import INTERVALS


def main():
    parser = argparse.ArgumentParser(description="Score candle direction from completed OHLCV bars.")
    parser.add_argument("command", choices=("predict", "evaluate"))
    parser.add_argument("csv", type=Path, help="CSV of completed candles for one market")
    parser.add_argument("--interval", choices=INTERVALS, default="15m", help="candle interval (default: 15m)")
    args = parser.parse_args()
    try:
        timestamps, bars = read_candles(args.csv)
        function = forecast if args.command == "predict" else evaluate
        result = function(timestamps, bars, args.interval)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
