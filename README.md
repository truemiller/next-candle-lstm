# Next Candle LSTM

Run the frozen two-candle v4 model on a local CSV. It predicts whether the next candle will close above or below its open. In a historical test on GBP/JPY, the model got **99,990 of 190,800 candles right (52.41%)**. Always predicting up got **95,896 right (50.26%)** on the same candles. See the [lookback comparison](#lookback-comparison) for how the longer variants performed.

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

## Research data and training

Python imported monthly exchange archives and forex source files into a local DuckDB warehouse. Its catalog recorded the provider, symbol, interval, coverage and source hashes. The training loader opened DuckDB read-only and selected one identified dataset per symbol and interval. Each bar carried open, high, low, close and volume (OHLCV) and an `available_at` timestamp for when the candle had completed. This kept overlapping source snapshots from entering the same fit twice. [Binance public data](https://github.com/binance/binance-public-data), [DuckDB Python client](https://duckdb.org/docs/stable/clients/python/overview)

The v4 fit used **53,515,754 samples from 125 Binance spot pairs**, including BTC/USDT, ETH/USDT and SOL/USDT. Native five-minute candles supplied 37,635,124 samples across 76 streams. Native 15-minute candles supplied 15,880,630 samples across 125 streams. A stream is one symbol at one interval. Python computed the features within each stream, then pooled the completed examples to fit one shared model. Any gap restarted the rolling calculations. Separate DuckDB study tables retained the input bars, feature vectors, scaler, weights, predictions and evaluation metrics for replay.

The released model averages three single-layer long short-term memory networks (LSTMs). Each uses 32 hidden units, 0.2 dropout during training and a `tanh` output between -1 and +1. The seeds were 41, 42 and 43. PyTorch on CUDA trained each network using batches of 8,192, AdamW with 0.001 weight decay and learning rates of 0.001, 0.0003 and 0.0001 over three passes. The target was +1 for a candle that closed above its open, -1 below and 0 for a flat candle. Training minimized squared error against that target.

Weights and scaling statistics were fitted on Binance candles before 25 September 2026 UTC. The 25-26 September stopping set decided whether each pass improved the retained weights. The 27-28 September validation set compared lookbacks. The 29-30 September final test used **48 hourly BTC/USDT candles**. The separate foreign-exchange test used **15-minute GBP/JPY** candles from November 2012 to March 2022. It reused the frozen Binance weights and scaler. The Binance fit includes dates after the forex series ends, so the GBP/JPY result measures historical transfer to another instrument.

## Model inputs

Each input candle supplies **36 numeric features**. `O`, `H`, `L`, `C` and `V` below mean the candle's open, high, low, close and volume. `log` is the natural logarithm, and `log1p(x)` means `log(1 + x)`.

| Feature group | Count | What the model sees |
| --- | ---: | --- |
| Opening gap, range and wicks | 4 | `log(O / previous close)`, `log(H / L)`, `log(H / max(O, C))`, `log(min(O, C) / L)`. |
| Volume and volatility | 3 | Change in `log1p(V)` from the previous candle, current `log1p(V)` minus its 20-candle mean, and the population standard deviation of 20 log close-to-close returns. The rolling windows include the current completed candle. |
| Return and body changes | 2 | The current log close-to-close return and `log(C / O)`, each minus its own mean over the preceding 28 candles. |
| Recent candle direction | 3 | `2 * fraction of down candles - 1` over the latest 28 candles, its change from the preceding 28-candle window, and the change in the down flag from the previous candle. A candle is down when `C < O`. |
| Positions inside the range | 4 | For each `P` in `O`, `H`, `L`, `C`, compute `100 * (P - L) / (H - L)`. These four values are zero when `H == L`. |
| Distances between prices | 18 | For each of open-high, open-low, open-close, high-low, high-close and low-close, compute the gap `g = 100 * abs(A - B) / O`, the volume per gap `log1p(V / g)`, and a flag for `g == 0`. The volume-per-gap feature is zero when the gap is zero. |
| Flat price range and interval | 2 | A flag for `H == L` and `log1p(interval in minutes)`. |

For example, when the open is 100, high is 104 and close is 101, the high-to-open gap is 4% and the high-to-close gap is 3%. Both use the open as the denominator. The model standardizes each feature using its training mean and standard deviation, then clips it to the range from -8 to +8. The longest feature uses 56 completed candles. The two-candle network needs 57 consecutive bars to fill both feature rows. [Feature implementation](next_candle_lstm/features.py)

## Lookback comparison

The corrected v4 study trained **seven variants**, with 1, 2, 3, 5, 8, 13 and 21 input candles. Each variant faced the same 5,760 Binance validation targets and the same 190,800 GBP/JPY targets. The archived predictions were rounded to two decimals. A zero score made no directional call and counted as a miss in the all-target column. Coverage is the fraction of targets given a nonzero prediction.

| Input candles | Binance validation points vs zero | GBP/JPY accuracy on all targets | GBP/JPY accuracy on calls | GBP/JPY coverage | GBP/JPY points vs zero |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -5.4784 | 48.30% | 52.69% | 91.66% | +691.05 |
| **2** | **-3.8856** | 48.73% | 52.62% | 92.60% | +749.71 |
| 3 | -5.5215 | 48.89% | 52.72% | 92.73% | +779.32 |
| **5** | -7.8301 | 49.08% | 52.75% | 93.04% | **+815.82** |
| 8 | -11.1963 | 49.43% | 52.66% | 93.88% | +780.28 |
| 13 | -6.5672 | 49.71% | 52.75% | 94.25% | +779.73 |
| **21** | -5.0736 | **49.84%** | **52.79%** | 94.40% | +790.72 |

**21 candles led on GBP/JPY direction accuracy. Five led on GBP/JPY forecast points.** Points use `1 - (score - outcome)^2`, and the table subtracts the points earned by giving every target a zero score. Always predicting up was correct on 50.26% of all GBP/JPY targets. On Binance validation, two candles scored highest among the seven candidates, although all seven scored below the zero-score baseline. The GBP/JPY comparison came after that selection.

A CPU replay using the same seven frozen checkpoints and scaler removed score rounding. On all 190,800 GBP/JPY targets, the accuracy for 1, 2, 3, 5, 8, 13 and 21 candles was 52.46%, 52.42%, 52.55%, 52.51%, 52.49%, 52.58% and **52.62%**, respectively. The 21-candle model got 383 more directions right than the two-candle model in that replay, a difference of 0.20 percentage points.

The later full-precision retraining carried forward the selected two-candle length. It is the checkpoint released here and scored **52.41% over all 190,800 GBP/JPY targets** and **30 of 48 (62.50%)** on the short BTC/USDT hourly test. Always predicting down scored 28 of 48 on that BTC/USDT test. The seven-way table uses the earlier training and rounding rules.

To replay the full-precision GBP/JPY test, use `GBPJPYm15.csv` at commit `34e948c5f454791f67efc9b84f99340cca0d9b08`. Treat `Date` as the bar open, add 15 minutes for `available_at`, and map `tick_volume` to `volume`. The original replay attaches UTC to the provider's undocumented source clock and preserves its prices and gaps. [ejtraderLabs historical forex data](https://github.com/ejtraderLabs/historical-data/tree/34e948c5f454791f67efc9b84f99340cca0d9b08/GBPJPY)

![GBP/JPY price and cumulative forecast points in the frozen v4 transfer test](docs/images/gbpjpy-v4-forecast-points.png)

The bottom panel ends 753.10 forecast points above zero certainty under the archived full-precision scoring rule. The points measure forecast quality under that rule.

## Model families

| Model | Input and design | Candle test |
| --- | --- | --- |
| v1 daily classifier | 30 daily BTC/USDT candles with nine price and volume features per candle. | 52.60% direction accuracy in 2025 validation and 47.33% in the January-August 2026 comparison. |
| v2 daily residual ensemble | Tested 14 and 30 daily candles. The selected 30-candle model learned an adjustment to a recent down-candle frequency estimate. | 51.51% validation accuracy and 48.15% on the later BTC/USDT comparison. Previous-candle direction scored 53.50% on the later period. |
| v4 daily signed-score experiment | Seven daily input lengths on a common BTC/USDT cohort. The model predicted a signed score and selected five candles on validation forecast points. | The five-candle model scored 42.39% on all 243 later targets. Its forecast points ranked highest among those candidates. |
| v4 multi-market geometry ensemble | 36 features, including OHLC gaps and volume-per-gap ratios. The corrected sweep compared seven lengths. The released model uses two. | See the [lookback comparison](#lookback-comparison) for Binance and GBP/JPY. |
| v5 on-balance volume variants | Two candles and 37 features. Compared a raw cumulative signed-volume version at 16 hidden units with 28-candle normalized signed volume at 16, 32 and 64 hidden units. | Binance fitting expanded to 57,569,669 samples across 506 streams. The same historical GBP/JPY series was reused for evaluation. |
| v6 swap-candle transfer | Reused frozen v5 weights on 15-minute candles built from swaps, including WETH/USDT on Ethereum and WETH/USDC on Base. | A separate crypto instrument transfer with the original Binance scaler and weights. |

An additional v4 hidden-width sweep held the GBP/JPY cohort and scoring rule fixed. At the strict `abs(score) > 0.01` cutoff, the 16-, 32- and 64-unit models earned **1,763.66**, **1,712.12** and **1,746.16** forecast points respectively. These runs used the same 190,800 targets. The cutoff excluded small scores from earning points, so those figures use a different scoring rule from the seven-lookback table.

### V5 volume and width comparison

On-balance volume assigns each candle's volume the sign of its close-to-close price change. Raw on-balance volume accumulates those signed values. The normalized feature divides the last 28 candles' signed volume by their total volume. The four v5 variants below had the same 200,636 eligible GBP/JPY targets. This eligibility set is larger than v4's seven-lookback cohort.

| Volume feature | Hidden units | Direction accuracy on all targets | Accuracy above `abs(score) > 0.01` | Coverage at that cutoff |
| --- | ---: | ---: | ---: | ---: |
| Raw | 16 | 52.49% | 52.95% | 81.98% |
| Normalized | 16 | 52.45% | **52.98%** | 81.72% |
| Normalized | 32 | 52.42% | 52.95% | 83.89% |
| Normalized | 64 | **52.52%** | 52.97% | **85.14%** |

## Technologies

| Stage | Tools |
| --- | --- |
| Train the original ensemble | [PyTorch](https://github.com/pytorch/pytorch) on CUDA |
| Store candles, checkpoints and replay results | [DuckDB](https://github.com/duckdb/duckdb) |
| Compute training features and report findings | [pandas](https://github.com/pandas-dev/pandas), [Jupyter Notebook](https://github.com/jupyter/notebook) and [Matplotlib](https://github.com/matplotlib/matplotlib) |
| Run this release locally | [CPython](https://github.com/python/cpython) and [NumPy](https://github.com/numpy/numpy) |

## Acknowledgements

This project was built with support from ChatGPT Codex. Codex helped extract the trained model, verify that the standalone version reproduced the archived forecasts, and document the research and security checks.
