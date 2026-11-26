# Forecast data sources

The CSVs add the frozen model's research forecasts and points to the recorded open and close of each candle. The exports use ISO 8601 timestamps and preserve the source price scale. The threshold call records the direction the score supports. These exports describe a historical replay.

- **BTC/USDT hourly candles** come from Binance Vision. The Binance Vision market data, exports and derived research charts carry [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) terms. Binance Vision's dataset terms also cover models trained on those data, including the model used for this replay. [Binance Vision dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
- **GBP/JPY 15-minute source prices** come from ejtraderLabs historical data at revision `34e948c5f454791f67efc9b84f99340cca0d9b08`. The export treats the original time as the candle open and uses UTC as a source-clock convention. [Source archive](https://github.com/ejtraderLabs/historical-data/tree/34e948c5f454791f67efc9b84f99340cca0d9b08/GBPJPY), [Apache 2.0 source-data licence](ejtrader-LICENSE.txt)
