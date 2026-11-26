# Next Candle LSTM

Run the frozen v4 next-candle model on a local CSV. It predicts whether the next candle will close above or below its open. In a historical test on GBPJPY, the model got **99,990 of 190,800 candles right (52.41%)**. Always predicting up got **95,896 right (50.26%)** on the same candles. The test transferred a model trained on Binance to a different market.

## Run a forecast

Use CPython 3.13. NumPy is the only runtime dependency. The model runs on a CPU and reads local files. It requires no market-data account or API keys. [Security review](SECURITY-AUDIT.md)

```sh
git clone https://github.com/truemiller/next-candle-lstm.git
cd next-candle-lstm
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the pinned wheel and run either command from the repository root.

```sh
python -m pip install --index-url https://pypi.org/simple --no-deps --require-hashes --only-binary=:all: -r requirements.txt
python -m next_candle_lstm predict candles.csv --interval 15m
python -m next_candle_lstm evaluate candles.csv --interval 15m
```

Supply `available_at,open,high,low,close,volume` for one market and interval. `available_at` is the time the completed candle closes, with a timezone offset, for example `2026-11-19T14:15:00Z`. Use ascending timestamps without duplicates. Leave gaps as they occurred. The feature history restarts after each gap. Supported intervals are `5m`, `15m`, `1h`, `4h`, `1d` and `1w`.

`predict` needs 57 contiguous completed candles at the end of the file. It reports the next interval, direction and a signed model score from -1 to +1. Positive means up, negative means down and zero means undecided. The score expresses the model's directional strength. Forecasts with an absolute score above 0.01 pass the archived research threshold.

`evaluate` needs at least one run of 77 contiguous candles because it preserves the original test's common eligibility rule. It reports all-candle accuracy, the always-up and previous-candle baselines, and the accuracy and count above the score threshold. A directional forecast on a flat candle counts as a miss.

![Command-line output from a forecast on synthetic candles](docs/images/cli-output.png)

## What we trained and tested

The project began with daily BTC/USDT classifiers. The v1 model scored 52.60% during validation and 47.33% on its later comparison. The v2 ensemble scored 51.51% during validation and 48.15% on the same comparison period. The simple previous-candle baseline scored 53.50% in that later period. These experiments motivated separate reporting by period and baseline.

The released v4 is a three-member ensemble of long short-term memory networks (LSTMs), with 32 hidden units per member. It takes two completed candles. Each contains 36 features derived from open, high, low, close and volume, including rolling measures of candle direction and price movement. The ensemble was fitted on 53,515,754 eligible Binance spot samples from 125 pairs across 201 pair-and-interval streams. The frozen weights and scaling statistics come from Binance alone. [Binance spot candle data](https://github.com/binance/binance-public-data)

Each target is the sign of the next candle's close minus its open. The three training runs used different random seeds. They fitted the weights with AdamW and squared error on Binance candles before 25 September 2026 UTC. Three passes used progressively smaller learning rates. A candidate checkpoint replaced the previous checkpoint only if its forecast-points score improved on the 25-26 September stopping set. The 27-28 September validation and 29-30 September BTC/USDT test came later. At inference, the three scores are averaged and their sign gives the direction.

| Evaluation | Model direction accuracy | Simple baseline |
| --- | ---: | ---: |
| GBPJPY 15-minute transfer, November 2012 to March 2022 | 99,990 / 190,800 (52.41%) | Always up, 95,896 / 190,800 (50.26%) |
| BTC/USDT one-hour chronological test, 29-30 September 2026 UTC | 30 / 48 (62.50%) | Always down, 28 / 48 (58.33%) |

GBPJPY supplied no fitting, scaling or model selection data. The Binance training includes dates after the GBPJPY series ends, so this measures transfer to a different instrument using historical data. The small BTC/USDT test followed training and validation, and the preceding validation scored below the zero-certainty baseline on the original forecast-points metric. The full-history BTC/USDT charts in the original study also cover dates within the training period.

To replay the GBPJPY test, use the source `GBPJPYm15.csv` at commit `34e948c5f454791f67efc9b84f99340cca0d9b08`. Treat `Date` as the bar open, add 15 minutes for `available_at`, and use `tick_volume` for `volume`. The provider's timezone is undocumented. The archived replay attaches UTC as a computational convention and preserves the supplied prices and gaps. [ejtraderLabs historical forex data](https://github.com/ejtraderLabs/historical-data/tree/34e948c5f454791f67efc9b84f99340cca0d9b08/GBPJPY)

![GBPJPY price and cumulative forecast points in the frozen v4 transfer test](docs/images/gbpjpy-v4-forecast-points.png)

The chart uses the original full-precision forecast scoring rule. The blue line in the bottom panel ends 753.10 forecast points above zero certainty. These points score predictions under that study's rule. They do not measure returns from buying or selling GBPJPY.

## Later models and live inference

The v5 study added normalised on-balance volume, a measure of how trading volume moves with price direction. Its later transfer test on Polymarket used market payouts tied to Chainlink's BTC/USD reference. The main v5 model scored **47.98%** on the 1,534 of 2,016 five-minute contracts for which it issued a direction from 12 to 18 November 2026. A calibrated variant scored **52.88%** by predicting Down throughout, matching the most common outcome. A separate v6 experiment applied frozen v5 weights to Uniswap swap candles. Its simulated strategy lost money across all three tested pools, with larger losses after pool fees.

![Daily and cumulative raw direction accuracy for three frozen v5 models on Polymarket](docs/images/polymarket-v5-raw-accuracy.png)

The later Polymarket-specific opening model ran in a live public-data observer on 19 November 2026. The observer generated current and upcoming contract forecasts. Those contracts settle on a different price reference from the Binance candles used as model input. The live observer and this repository's v4 candle model are separate systems.

The opening model scored **57.24%** in a retrospective replay of the already examined 12-18 November period. A separate replay of the first 12 hours of 19 November UTC, without refitting, scored **80 of 144 (55.56%)** at contract opening. Five minutes before opening, the upcoming model scored **70 of 143 (48.95%)**. These are historical forecast comparisons. The live observer's evidence shows inference on incoming data, while execution and returns require their own evidence.

The live observer refreshed completed Binance candles alongside Polymarket quotes. A separate estimator updated the current contract's forecast as the Chainlink reference and more of the five-minute window became available. The earlier transfer study found that Binance candle direction matched settlement on 88.39% of the sampled windows. A candle classifier and an event-settlement classifier can therefore disagree even when each receives its expected inputs. [Polymarket repositories](https://github.com/Polymarket), [Chainlink](https://github.com/smartcontractkit/chainlink)

## Technologies

| Stage | Tools |
| --- | --- |
| Train the original ensemble | [PyTorch](https://github.com/pytorch/pytorch) on CUDA |
| Store candles, checkpoints and replay results | [DuckDB](https://github.com/duckdb/duckdb) |
| Compute training features and report findings | [pandas](https://github.com/pandas-dev/pandas), [Jupyter Notebook](https://github.com/jupyter/notebook) and [Matplotlib](https://github.com/matplotlib/matplotlib) |
| Run this release locally | [CPython](https://github.com/python/cpython) and [NumPy](https://github.com/numpy/numpy) |

## Acknowledgements

This project was built with support from ChatGPT Codex. Codex helped extract the trained model, verify that the standalone version reproduced the archived forecasts, and document the research and security checks.
