# Next Candle LSTM

Forecast the next candle's direction from completed market data. In a historical GBP/JPY test, the released model had a **2.15 percentage-point accuracy edge** over always predicting up. It got **4,094 more directions right** across the same 190,800 candles (52.41% vs 50.26%).

The model runs locally on a CPU. [Run a forecast](#run-a-forecast) | [Compare models](#model-families) | [View price and forecast history](#full-price-and-forecast-history) | [Download the CSVs](#forecast-data)

## Run a forecast

Use CPython 3.13.

```sh
git clone https://github.com/truemiller/next-candle-lstm.git
cd next-candle-lstm
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install --index-url https://pypi.org/simple --no-deps --require-hashes --only-binary=:all: -r requirements.txt
python -m next_candle_lstm predict candles.csv --interval 15m
python -m next_candle_lstm evaluate candles.csv --interval 15m
```

Use `available_at,open,high,low,close,volume` for a single market and interval. `available_at` is the completed candle's close time with a timezone offset, such as `2026-11-19T14:15:00Z`. Supply candles in ascending order and preserve gaps. The CLI accepts `5m`, `15m`, `1h`, `4h`, `1d` and `1w`.

- `predict` takes at least 57 consecutive completed candles. A positive score points up and a negative score points down. Scores with magnitude above 0.01 pass the research cutoff.
- `evaluate` takes at least 77 consecutive candles. It reports direction accuracy, the always-up and previous-candle references, and the share of forecasts that pass the cutoff.

<details>
<summary>Example forecast output</summary>

![Command-line output from a forecast on synthetic candles](docs/images/cli-output.png)

</details>

## Model families

| Version | What it added | What the comparison showed |
| --- | --- | --- |
| **v1** Daily classifier | Started with 30 BTC/USDT candles and nine price and volume features per candle. | Set the learned baseline at 115 correct out of 243 daily directions. |
| **v2** Frequency plus LSTM | Started with recent down-candle frequency and learned an adjustment. Compared 14- and 30-candle inputs. | Got **two more directions right** on the same 243 days. Average monthly up/down accuracy rose from 49.28% to 53.21% when both directions counted equally. |
| **v4** Signed score and candle shape | Added a score for direction and strength, then added the distances between candle prices. | Candle-shape features added **3,843 correct calls** in a matched FET/USDT test. The released multi-market model beat always-up by **4,094 correct calls** in the GBP/JPY transfer. |
| **v5** Signed volume and model width | Added on-balance volume and compared 16, 32 and 64 hidden units, the numbers the LSTM carries between steps. | The 64-unit normalised-volume variant scored **172 more correct directions** than the released v4 on the same 190,800 GBP/JPY candles. |
| **v6** Swap-candle transfer | Used the frozen v5 settings on candles built from swaps on Ethereum and Base. | Extended the transfer test to a different source of crypto candles using the same predictor. |

![Stacked accuracy comparison on matched BTC/USDT daily and GBP/JPY 15-minute targets](docs/images/model-comparison.png)

Each group uses the same target candles for every row. Green is the share of correct directions. The daily comparison covers January-August 2026. The separate FET/USDT candle-shape test scored 39.47% before adding geometry, 39.95% with geometry and 43.96% for always-up.

## Full price and forecast history

Price and cumulative forecast points share the same date axis. Points measure how close the model's score came to the actual direction. The plots show points above a score of zero on every target.

![GBP/JPY full price history above cumulative forecast points](docs/images/gbpjpy-v4-forecast-points.png)

**GBP/JPY, 15 minutes.** The frozen Binance-trained model scored 190,800 targets from November 2012 to March 2022. It finished **753.10 points** above zero certainty. Prices use the source's recorded units.

![BTC/USDT full price history above cumulative forecast points](docs/images/btcusdt-v4-forecast-points.png)

**BTC/USDT, hourly.** The chart covers 43,670 forecasts from October 2021 to September 2026, including dates within the fitting period. The separate 48-hour chronological test at the end gave **30 correct directions** against **28** for always down.

## Forecast data

- [Download the GBP/JPY 15-minute CSV](https://raw.githubusercontent.com/truemiller/next-candle-lstm/main/data/gbpjpy-15m-forecasts.csv) for all 230,400 source candles.
- [Download the BTC/USDT hourly CSV](https://raw.githubusercontent.com/truemiller/next-candle-lstm/main/data/btcusdt-hourly-forecasts.csv) for all 43,822 source candles.

Every row gives the candle's timestamps, open and close, observed direction, and forecast when available. `certainty` is the signed model score. `threshold_call` gives the model's up, down or wait signal at the 0.01 cutoff. These fields record research forecasts. The original scoring rule gives every scored row `1 - (certainty - outcome)^2` points, where the outcome is +1 for up, 0 for flat and -1 for down. `zero_certainty_points` gives the same formula with a score of zero.

To reproduce either history chart, plot `close` and `cumulative_points_above_zero` against `target_close_at` in aligned panels. Unscored candles still have prices and carry blank point values. In the BTC file, `evaluation` marks the 48 targets in the chronological test. The GBP/JPY timestamps use UTC as a convention for the provider's source clock.

[Data sources and attribution](data/SOURCES.md)

## Research data and training

Python used [DuckDB](https://duckdb.org/docs/stable/clients/python/overview) to store and query the candle history, feature vectors, training scaler, checkpoints and forecasts. The data catalog kept source identities and hashes. Each series used one identified set of candles for one market and interval, with rolling features restarting at gaps. The v4 fit pooled **53.5 million examples** across 125 Binance spot pairs, including BTC/USDT, ETH/USDT and SOL/USDT. [Binance spot data](https://github.com/binance/binance-public-data)

### How the model learns

The LSTM reads the input rows in order, carrying a small state from the first candle to the second. Each forecast starts with a fresh state. During training, the next candle's direction supplied the target. PyTorch measured squared error and used **backpropagation through time** to trace how each weight affected that error across both input steps. AdamW used those gradients to update the weights. The released score averages three independently seeded networks. [PyTorch automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)

### How we checked what it learned

- **Time separation.** Fit the weights and scaler on earlier Binance candles. Use 25-26 September 2026 for checkpoint selection, 27-28 September for lookback selection and 29-30 September for the hourly BTC/USDT test. Each forecast uses features from candles complete at its decision time.
- **Overfitting.** Apply dropout to the final hidden output and weight decay during training. Keep a newer checkpoint when it improves on the later stopping set. For seed 41, the first pass remained the checkpoint after two further passes because it scored best on those later candles.
- **Underfitting.** Test richer inputs, seven lookbacks and several hidden widths. This checks whether a larger model or more context learns a useful pattern. Use simple direction rules alongside the network to measure what the extra model complexity adds.
- **Memorisation.** Run the frozen Binance weights and scaler on the separate GBP/JPY instrument. That test measures transfer across markets on historical data. The final 48-hour BTC/USDT test provides a separate chronological check.

<details>
<summary>Training settings and replay details</summary>

Each v4 network has one 32-unit LSTM layer, 20% dropout on its final hidden output and a `tanh` head that maps the score to -1 through +1. Seeds 41, 42 and 43 each tried three passes at learning rates 0.001, 0.0003 and 0.0001. PyTorch on CUDA used 8,192-example batches, AdamW weight decay of 0.001 and a maximum gradient norm of 1.0. Each pass started from the best retained checkpoint.

Fitting used 37,635,124 examples from five-minute Binance candles and 15,880,630 from 15-minute candles. The separate GBP/JPY series covers November 2012 to March 2022. The fit includes later Binance dates, so the forex result measures transfer to a different instrument.

Replay the GBP/JPY forecast from `GBPJPYm15.csv` at commit `34e948c5f454791f67efc9b84f99340cca0d9b08`. Treat `Date` as the bar open, add 15 minutes for `available_at`, and map `tick_volume` to `volume`. [ejtraderLabs historical forex data](https://github.com/ejtraderLabs/historical-data/tree/34e948c5f454791f67efc9b84f99340cca0d9b08/GBPJPY)

</details>

## Model inputs

Each candle contributes **36 features**, including high-to-open and high-to-close distances. For an open of 100, a high of 104 and a close of 101, those distances are 4% and 3%. Both use the open as the denominator. The two input rows include rolling summaries that span up to 57 completed candles.

<details>
<summary>All 36 inputs and formulas</summary>

`O`, `H`, `L`, `C` and `V` are open, high, low, close and volume. `log` is the natural logarithm and `log1p(x)` means `log(1 + x)`.

| Feature group | Count | Inputs |
| --- | ---: | --- |
| Opening gap, range and wicks | 4 | `log(O / previous close)`, `log(H / L)`, `log(H / max(O, C))` and `log(min(O, C) / L)`. |
| Volume and volatility | 3 | Change in `log1p(V)`, current `log1p(V)` minus its 20-candle mean, and the population standard deviation of 20 log close-to-close returns. These rolling windows include the current completed candle. |
| Return and body | 2 | Current log close-to-close return and `log(C / O)`, each minus its own mean over the preceding 28 candles. |
| Recent direction | 3 | `2 * fraction down - 1` over 28 candles, its change from the preceding 28-candle window, and the change in the down flag from the previous candle. Down means `C < O`. |
| Positions in the range | 4 | `100 * (P - L) / (H - L)` for each of the four prices. A flat range gives four zeros. |
| Pairwise distances | 18 | For open-high, open-low, open-close, high-low, high-close and low-close, compute `g = 100 * abs(A - B) / O`, `log1p(V / g)` and a zero-gap flag. A zero gap gives zero for the volume ratio. |
| Flat range and interval | 2 | A flag for `H == L` and `log1p(interval in minutes)`. |

Each input is standardised using its training mean and standard deviation, then clipped to -8 through +8. [Feature implementation](next_candle_lstm/features.py)

</details>

## Lookback comparison

The archive compared **seven variants** with 1, 2, 3, 5, 8, 13 and 21 input candles. **21** led GBP/JPY direction accuracy at 52.62% in the unrounded replay. **Five** led on GBP/JPY forecast points in the original rounded sweep. **Two** led the Binance validation comparison and carried forward to the full-precision release.

<details>
<summary>All seven lookbacks and the v5 width sweep</summary>

Each lookback used the same 5,760 Binance validation targets and 190,800 GBP/JPY targets. The unrounded replay reused the seven archived checkpoints and their scaler. The original forecast-points columns use the archived two-decimal scores. Coverage is the share of rounded scores giving a direction.

| Candles | GBP/JPY accuracy, unrounded replay | GBP/JPY accuracy on rounded calls (coverage) | GBP/JPY points above zero | Binance validation points above zero |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 52.46% | 52.69% (91.66%) | +691.05 | -5.4784 |
| 2 | 52.42% | 52.62% (92.60%) | +749.71 | **-3.8856** |
| 3 | 52.55% | 52.72% (92.73%) | +779.32 | -5.5215 |
| 5 | 52.51% | 52.75% (93.04%) | **+815.82** | -7.8301 |
| 8 | 52.49% | 52.66% (93.88%) | +780.28 | -11.1963 |
| 13 | 52.58% | 52.75% (94.25%) | +779.73 | -6.5672 |
| 21 | **52.62%** | **52.79% (94.40%)** | +790.72 | -5.0736 |

The separately trained full-precision two-candle release scored 52.41% on that GBP/JPY cohort. The v5 variants below used a different, shared GBP/JPY cohort of 200,636 targets. Normalised on-balance volume divides the last 28 candles' signed volume by their total volume.

| V5 volume feature | Hidden units | All-target accuracy | Accuracy above 0.01 | Coverage at that cutoff |
| --- | ---: | ---: | ---: | ---: |
| Raw | 16 | 52.49% | 52.95% | 81.98% |
| Normalised | 16 | 52.45% | **52.98%** | 81.72% |
| Normalised | 32 | 52.42% | 52.95% | 83.89% |
| Normalised | 64 | **52.52%** | 52.97% | **85.14%** |

</details>

## Technologies

[PyTorch](https://github.com/pytorch/pytorch) trained the networks. [DuckDB](https://github.com/duckdb/duckdb) and [pandas](https://github.com/pandas-dev/pandas) prepared and stored research data. [Jupyter](https://github.com/jupyter/notebook) and [Matplotlib](https://github.com/matplotlib/matplotlib) presented the evaluation. This release runs on [CPython](https://github.com/python/cpython) with a single pinned [NumPy](https://github.com/numpy/numpy) dependency. [Security audit](SECURITY-AUDIT.md)

## Acknowledgements

This project was built with support from ChatGPT Codex. Codex helped extract the model, verify the replay and document the results.
