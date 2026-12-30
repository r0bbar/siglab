import sys
import logging
import argparse
from datetime import datetime, timedelta
import time
from enum import Enum
from typing import Dict, Union
import asyncio
import pandas as pd

from siglab_py.util.market_data_util import fetch_candles, PolygonMarketDataProvider
from siglab_py.util.analytic_util import compute_candles_stats

'''
polygon.io (massive) version of futu_candles_ta_to_csv.py - US equities / ETFs.
Same params and same output shape, so both routes land comparable CSVs.

Usage:
    set PYTHONPATH=%PYTHONPATH%;C:\dev\siglab   (parent of the siglab_py package)
    python polygonio_candles_ta_to_csv.py --symbol NVDA --candle_size 15m --start_date "2025-12-30 00:00:00" --end_date "2026-12-30 00:00:00" --api_key <POLYGON_API_KEY> --compute_ta Y --pypy_compatible N --output_filename candles_ta_NVDA_15m.csv

Notes:
    - symbol is the PLAIN US ticker (NVDA). Do NOT prefix "US." - that is the Futu form and belongs to futu_candles_ta_to_csv.py.
    - aggregates are pulled with extended_hours=true (pre/post market bars included), see PolygonMarketDataProvider.fetch_ohlcv.
    - --rate_limit_ms: free tiers are ~5 calls/minute -> pass 12000. Paid subscriptions keep the default 0.
    - --output_filename defaults to candles_ta_$SYMBOL$.csv - the SAME name for a 15m and a 1h dump of one symbol, so pass it explicitly.
    - --compute_ta Y is slow; pass N for a raw candles dump.

This script is pypy compatible. Set "pypy_compatible" to True, in which case compute_candles_stats will skip calculations which require scipy / statsmodels / scikit-learn.
'''
end_date : datetime = datetime.today()
end_date = datetime(end_date.year, end_date.month, end_date.day)
start_date : datetime = end_date - timedelta(days=365)

param : Dict = {
    'symbol' : None,
    'start_date' : start_date,
    'end_date' : end_date,
    'api_key' : None,
    'rate_limit_ms' : 0,
    'output_filename' : 'candles_ta_$SYMBOL$.csv'
}

class LogLevel(Enum):
    CRITICAL = 50
    ERROR = 40
    WARNING = 30
    INFO = 20
    DEBUG = 10
    NOTSET = 0

logging.Formatter.converter = time.gmtime
logger = logging.getLogger()
log_level = logging.INFO
logger.setLevel(log_level)
format_str = '%(asctime)s %(message)s'
formatter = logging.Formatter(format_str)
sh = logging.StreamHandler()
sh.setLevel(log_level)
sh.setFormatter(formatter)
logger.addHandler(sh)

def log(message : str, log_level : LogLevel = LogLevel.INFO):
    if log_level.value<LogLevel.WARNING.value:
        logger.info(f"{datetime.now()} {message}")
    elif log_level.value==LogLevel.WARNING.value:
        logger.warning(f"{datetime.now()} {message}")
    elif log_level.value==LogLevel.ERROR.value:
        logger.error(f"{datetime.now()} {message}")

def parse_args():
    parser = argparse.ArgumentParser() # type: ignore
    parser.add_argument("--symbol", help="US ticker, example NVDA (no 'US.' prefix)", required=True)
    parser.add_argument("--start_date", help="Format: %%Y-%%m-%%d %%H:%%M:%%S", default=None)
    parser.add_argument("--end_date", help="Format: %%Y-%%m-%%d %%H:%%M:%%S", default=None)
    parser.add_argument("--api_key", help="polygon.io (massive) API key", required=True)
    parser.add_argument("--rate_limit_ms", help="Milliseconds between polygon.io calls. 0 for paid tiers, ~12000 for free tiers.", default=0)
    parser.add_argument("--candle_size", help="candle interval: 1m, 15m, 1h, 1d... etc", default='1h')
    parser.add_argument("--compute_ta", help="Compute technical indicators?. Y or N (default).", default='N')
    parser.add_argument("--ma_long_intervals", help="Sliding Window size in number of intervals for higher timeframe", default=24)
    parser.add_argument("--ma_short_intervals", help="Sliding Window size in number of intervals for lower timeframe", default=8)
    parser.add_argument("--boillenger_std_multiples", help="Boillenger bands: # std", default=2)
    parser.add_argument("--pypy_compatible", help="If Y, analytic_util skips indicators requiring scipy / statsmodels. Y or N (default).", default='N')
    parser.add_argument("--output_filename", help="Output csv file name. Default: candles_ta_$SYMBOL$.csv ($SYMBOL$ is substituted with the symbol).", default=None)

    args = parser.parse_args()

    param['symbol'] = args.symbol.strip().upper()
    param['start_date'] = datetime.strptime(args.start_date, "%Y-%m-%d %H:%M:%S") if args.start_date else start_date
    param['end_date'] = datetime.strptime(args.end_date, "%Y-%m-%d %H:%M:%S") if args.end_date else end_date
    param['api_key'] = args.api_key
    param['rate_limit_ms'] = int(args.rate_limit_ms)
    param['candle_size'] = args.candle_size
    param['ma_long_intervals'] = int(args.ma_long_intervals)
    param['ma_short_intervals'] = int(args.ma_short_intervals)
    param['boillenger_std_multiples'] = int(args.boillenger_std_multiples)
    param['compute_ta'] = (args.compute_ta == 'Y')
    param['pypy_compatible'] = (args.pypy_compatible == 'Y')
    if args.output_filename:
        param['output_filename'] = args.output_filename
    param['output_filename'] = param['output_filename'].replace('$SYMBOL$', param['symbol'])
async def main():
    parse_args()

    fh = logging.FileHandler(f"polygonio_candles_ta_to_csv.log")
    fh.setLevel(log_level)
    fh.setFormatter(formatter)
    logger.addHandler(fh) # type: ignore

    exchange = PolygonMarketDataProvider(api_key=param['api_key'], rate_limit_ms=param['rate_limit_ms'])

    pd_candles: Union[pd.DataFrame, None] = fetch_candles(
            start_ts=int(param['start_date'].timestamp()),
            end_ts=int(param['end_date'].timestamp()),
            exchange=exchange,
            normalized_symbols=[ param['symbol'] ],
            candle_size=param['candle_size']
        )[param['symbol']]

    assert pd_candles is not None

    if pd_candles is not None:
        assert len(pd_candles) > 0, "No candles returned."
        expected_columns = {'exchange', 'symbol', 'timestamp_ms', 'open', 'high', 'low', 'close', 'volume', 'datetime_utc', 'datetime', 'year', 'month', 'day', 'hour', 'minute', 'week_of_month', 'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr'}
        assert set(pd_candles.columns) >= expected_columns, "Missing expected columns."
        assert pd_candles['timestamp_ms'].notna().all(), "timestamp_ms column contains NaN values."
        assert pd_candles['timestamp_ms'].is_monotonic_increasing, "Timestamps are not in ascending order."

    if param['compute_ta']:
        start = time.time()
        compute_candles_stats(
                                    pd_candles=pd_candles,
                                    boillenger_std_multiples=param['boillenger_std_multiples'],
                                    sliding_window_how_many_candles=param['ma_long_intervals'],
                                    slow_fast_interval_ratio=(param['ma_long_intervals']/param['ma_short_intervals']),
                                    pypy_compat=param['pypy_compatible']
                                )
        compute_candles_stats_elapsed_ms = int((time.time() - start) *1000)
        log(f"TA calculated, took {compute_candles_stats_elapsed_ms} ms")

    log(f"Candles (# rows: {pd_candles.shape[0]}) written to {param['output_filename']}")
    pd_candles.to_csv(param['output_filename'])

    sys.exit()

asyncio.run(main())

