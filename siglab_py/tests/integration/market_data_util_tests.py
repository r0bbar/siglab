import unittest
from datetime import datetime, timedelta
from typing import Union
import json
import logging
from pathlib import Path

from util.market_data_util import *
from exchanges.futubull import Futubull

from ccxt.binance import binance
from ccxt.bybit import bybit
from ccxt.okx import okx
from ccxt.deribit import deribit
from ccxt.base.exchange import Exchange

from futu import *


# @unittest.skip("Skip all integration tests.")
class MarketDataUtilTests(unittest.TestCase):
    def test_fetch_candles_polygonio(self):
        POLYGON_API_KEY = "xxxxx"
        rate_limit_ms : int = 10 # For free tiers, it's very restrictive 5 calls per minute (or 12 sec between calls). For paid subscriptions, set this to zero.
        polygonio = PolygonMarketDataProvider(api_key=POLYGON_API_KEY, rate_limit_ms=rate_limit_ms)
        '''
        Examples,
            stocks      SNDK, TLSA, AMZN, QQQ ... etc
            forex       C:EURUSD
            commodities C:XAGUSD (silver), C:XAUUSD (gold)
        '''
        symbol = 'C:XAGUSD'
        # dt_start : datetime = datetime.now() + timedelta(days=-1)
        dt_start = datetime(datetime.now().year,1,1)
        start_ts = dt_start.timestamp()
        dt_end = datetime.now() + timedelta(minutes=-60) # Depending on your plan, you may not have realtime data. If you try fetch data up to the minute, error: Your plan doesn't include this data timeframe.
        end_ts = dt_end.timestamp()
        candle_size = '1h'
        limit = 5000
        pd_candles: Union[pd.DataFrame, None] = polygonio.fetch_candles(symbols=[symbol], start_ts=start_ts, end_ts=end_ts, candle_size='1h', limit=limit)[symbol]
        
        assert pd_candles is not None

        if pd_candles is not None:
            assert len(pd_candles) > 0, "No candles returned."
            expected_columns = {'exchange', 'symbol', 'timestamp_ms', 'open', 'high', 'low', 'close', 'volume', 'datetime_utc', 'datetime', 'year', 'month', 'day', 'hour', 'minute', 'week_of_month', 'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr'}
            assert set(pd_candles.columns) >= expected_columns, "Missing expected columns."
            assert pd_candles['timestamp_ms'].notna().all(), "timestamp_ms column contains NaN values."
            assert pd_candles['timestamp_ms'].is_monotonic_increasing, "Timestamps are not in ascending order."

    def test_fetch_candles_ccxt(self):
        start_date : datetime = datetime(2024,1,1)
        end_date : datetime = datetime(2024,12,31)

        param = {
            'apiKey' : None,
            'secret' : None,
            'password' : None,
            'subaccount' : None,
            'rateLimit' : 100,    # In ms
            'options' : {
                'defaultType': 'swap'            }
        }

        exchange : Exchange = okx(param) # type: ignore
        normalized_symbols = [ 'BTC/USDT:USDT' ]
        pd_candles: Union[pd.DataFrame, None] = fetch_candles(
            start_ts=start_date.timestamp(),
            end_ts=end_date.timestamp(),
            exchange=exchange,
            normalized_symbols=normalized_symbols,
            candle_size='1h',
            logger=logging.getLogger()
        )[normalized_symbols[0]]

        assert pd_candles is not None

        if pd_candles is not None:
            assert len(pd_candles) > 0, "No candles returned."
            expected_columns = {
                'exchange', 'symbol', 'timestamp_ms', 'open', 'high', 'low', 'close', 'volume', 
                'datetime_utc', 'datetime', 'year', 'month', 'day', 'hour', 'minute', 'week_of_month', 
                'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr',
                'apac_session_high', 'emea_session_high', 'amer_session_high', 'apac_session_low', 'emea_session_low', 'amer_session_low',
                'apac_session_open', 'apac_session_close', 'emea_session_open', 'emea_session_close', 'amer_session_open', 'amer_session_close',
                'apac_continuation_bps', 'emea_continuation_bps', 'amer_continuation_bps'
                }
            assert set(pd_candles.columns) >= expected_columns, "Missing expected columns."
            assert pd_candles['timestamp_ms'].notna().all(), "timestamp_ms column contains NaN values."
            assert pd_candles['timestamp_ms'].is_monotonic_increasing, "Timestamps are not in ascending order."

            '''_*_session_high/low are NOT a sliding window, after a session closes its high/low must be frozen.
            Checked here on real exchange data (see unit test test_session_high_low_freeze_after_close for the spec):
                1) blank on a session's 1st bar -> no level inherited from the session that just closed
                2) exactly one value per flat stretch -> the level is a step, it does not keep sliding
                3) that value == the completed session's extreme -> frozen at the right number
            '''
            for reg in ['apac', 'emea', 'amer']:
                trading_hr_flag = pd_candles[f'{reg}_trading_hr'].astype(bool)
                session_id = (trading_hr_flag != trading_hr_flag.shift(fill_value=False)).cumsum().where(trading_hr_flag)
                session_start = trading_hr_flag & ~trading_hr_flag.shift(1, fill_value=False)
                outside_session = ~trading_hr_flag
                for col, agg_fn in (('high','max'), ('low','min')):
                    level = pd_candles[f'{reg}_session_{col}']
                    assert level.notna().any(), f"{reg}_session_{col} is all NaN."
                    assert level[session_start].isna().all(), f"{reg}_session_{col} is not blank at a session open (leaking the previous session)."
                    num_distinct_per_flat_stretch = level[outside_session].groupby(session_id.ffill()[outside_session]).nunique(dropna=True)
                    assert (num_distinct_per_flat_stretch<=1).all(), f"{reg}_session_{col} kept changing after the session closed (not frozen)."
                    completed_extreme = pd_candles[col].where(trading_hr_flag).groupby(session_id).transform(agg_fn)
                    level_diff = (level[outside_session] - completed_extreme.ffill()[outside_session]).abs()
                    assert (level_diff.dropna()<=1e-9).all(), f"{reg}_session_{col} is not the completed session extreme after the close."

            '''_*_continuation_bps: look-back on the chain AMER -> APAC -> EMEA -> AMER (see unit test
            test_session_continuation_bps for the spec). For each region:
                1) blank while the region's session is still open (its close is not known yet)
                2) |value| == the session's own move in bps = (session_close - session_open) / session_open * 10000
                3) sign = sign(own move) * sign(most recently CLOSED prior session in the chain) at the close bar
                   (+ Trend Continuation, - Mean ReVersion / fade)
                4) snapshot taken at the close bar, held until that region's next session opens: a prior session
                   that closes later in the gap (DST moves AMER's last bar 21:00 -> 20:00 UTC) must not flip it
                5) frozen after the close, until that region's next session opens
            '''
            for reg, prior_reg in (('apac', 'amer'), ('emea', 'apac'), ('amer', 'emea')):
                trading_hr_flag = pd_candles[f'{reg}_trading_hr'].astype(bool)
                session_id = (trading_hr_flag != trading_hr_flag.shift(fill_value=False)).cumsum().where(trading_hr_flag)
                session_start = trading_hr_flag & ~trading_hr_flag.shift(1, fill_value=False)
                session_last = trading_hr_flag & ~trading_hr_flag.shift(-1, fill_value=False)
                outside_session = ~trading_hr_flag
                continuation = pd_candles[f'{reg}_continuation_bps']
                own_move_bps = (pd_candles[f'{reg}_session_close'] - pd_candles[f'{reg}_session_open']) / pd_candles[f'{reg}_session_open'] * 10000
                prior_move_bps = (pd_candles[f'{prior_reg}_session_close'] - pd_candles[f'{prior_reg}_session_open']) / pd_candles[f'{prior_reg}_session_open'] * 10000
                assert continuation.notna().any(), f"{reg}_continuation_bps is all NaN."
                assert continuation[session_start].isna().all(), f"{reg}_continuation_bps is not blank at a session open."
                assert continuation[trading_hr_flag & ~session_last].isna().all(), f"{reg}_continuation_bps is populated while the session is still open."
                assert ((continuation.abs() - own_move_bps.abs()).abs().dropna()<=1e-9).all(), f"{reg}_continuation_bps magnitude is not the session's own move in bps."
                sign_diff = (np.sign(continuation[session_last]) - (np.sign(own_move_bps) * np.sign(prior_move_bps.ffill()))[session_last]).dropna()
                assert (sign_diff.abs()<=1e-9).all(), f"{reg}_continuation_bps does not follow the prior session in the chain at the session close."
                continuation_at_close = continuation.where(session_last).ffill()
                held_diff = (continuation - continuation_at_close).where(continuation.notna()).abs()
                assert (held_diff.dropna()<=1e-9).all(), f"{reg}_continuation_bps is not the value snapshot at the session close (held until the next session opens)."
                num_distinct_per_flat_stretch = continuation[outside_session].groupby(session_id.ffill()[outside_session]).nunique(dropna=True)
                assert (num_distinct_per_flat_stretch<=1).all(), f"{reg}_continuation_bps kept changing after the session closed (not frozen)."

    def test_fetch_candles_ccxt_with_ticker_change_map(self):
        ticker_change_map : List[Dict[str, Union[str, int]]] = [
            {
                'new_ticker' : 'XAU/USDT:USDT',
                'old_ticker' : 'XAUT/USDT:USDT',
                'cutoff_ms' : 1768464300000
            }
        ]

        start_date : datetime = datetime(2026,1,13,0,0,0)
        end_date : datetime = datetime(2026,1,15,18,0,0)

        param = {
            'apiKey' : None,
            'secret' : None,
            'password' : None,
            'subaccount' : None,
            'rateLimit' : 100,    # In ms
            'options' : {
                'defaultType': 'swap'            }
        }

        exchange : Exchange = okx(param) # type: ignore
        normalized_symbols = [ 'XAU/USDT:USDT' ]
        pd_candles: Union[pd.DataFrame, None] = fetch_candles(
            start_ts=start_date.timestamp(),
            end_ts=end_date.timestamp(),
            exchange=exchange,
            normalized_symbols=normalized_symbols,
            candle_size='1h',
            ticker_change_map=ticker_change_map,
            logger=logging.getLogger()
        )[normalized_symbols[0]]

        assert pd_candles is not None

    def test_fetch_trades_ccxt(self):
        param = {
            'apiKey' : None,
            'secret' : None,
            'password' : None,
            'subaccount' : None,
            'rateLimit' : 100,    # In ms
            'options' : {
                'defaultType': 'swap'            }
        }

        exchange : Exchange = okx(param) # type: ignore

        @retry(num_attempts=3, pause_between_retries_ms=1000)
        def _fetch_trades(exchange, symbol, since, limit) -> Union[List, NoReturn]:
            trades = exchange.fetch_trades(symbol=symbol, since=since, limit=limit)
            if trades and len(trades)>1:
                trades.sort(key=lambda x : x['timestamp'], reverse=False)
                assert(trades[0]['timestamp']<trades[-1]['timestamp'])
            return trades
        
        '''
        Caveats:
            since: Many exchanges don't actually respect 'since' parameter and only give you recent trades.
            limit: Generally exchanges give you recent hundred(s) trades and not more.
        
        Format:
            [
                ...
                {'info': {'instId': 'BTC-USDT-SWAP', 'side': 'buy', 'sz': '0.01', 'px': '73720.8', 'source': '0', 'tradeId': '2637932250', 'ts': '1780286404649'}, 'timestamp': 1780286404649, 'datetime': '2026-06-01T04:00:04.649Z', 'symbol': 'BTC/USDT:USDT', 'id': '2637932250', 'order': None, 'type': None, 'takerOrMaker': None, 'side': 'buy', 'price': 73720.8, 'amount': 0.01, 'cost': 7.37208, 'fee': {'cost': None, 'currency': None}, 'fees': []}
                ...
            ]
        '''
        trades = _fetch_trades(exchange=exchange, symbol="BTC/USDT:USDT", since=None, limit=1000)
        assert(trades)

    def test_aggregate_candles(self):
        end_date : datetime = datetime.today()
        start_date : datetime = end_date + timedelta(hours=-8)

        param = {
            'apiKey' : None,
            'secret' : None,
            'password' : None,
            'subaccount' : None,
            'rateLimit' : 100,    # In ms
            'options' : {
                'defaultType': 'swap'            }
        }

        exchange : Exchange = okx(param) # type: ignore
        normalized_symbols = [ 'BTC/USDT:USDT' ]
        pd_candles: Union[pd.DataFrame, None] = fetch_candles(
            start_ts=start_date.timestamp(),
            end_ts=end_date.timestamp(),
            exchange=exchange,
            normalized_symbols=normalized_symbols,
            candle_size='15m' # <---- aggregate 1m into 15m candles
        )[normalized_symbols[0]]

        assert pd_candles is not None
        pd_candles['timestamp_ms_gap'] = pd_candles['timestamp_ms'].diff()
        timestamp_ms_gap_median = pd_candles['timestamp_ms_gap'].median()
        NUM_MS_IN_1HR = 60*60*1000
        expected_15m_gap_ms = NUM_MS_IN_1HR/4
        assert(timestamp_ms_gap_median==expected_15m_gap_ms)
        total_num_rows = pd_candles.shape[0]
        num_rows_with_15min_gaps = pd_candles[pd_candles.timestamp_ms_gap!=timestamp_ms_gap_median].shape[0]
        assert(num_rows_with_15min_gaps/total_num_rows <= 0.4) # Why not 100% match? minute bars may have gaps (Also depends on what ticker)

    def test_fetch_funding_rates(self):
        NUM_DAYS : int = 365
        end_date : datetime = datetime.today()
        start_date : datetime = end_date + timedelta(days=-NUM_DAYS)
        param = {
            'apiKey' : None,
            'secret' : None,
            'password' : None,
            'subaccount' : None,
            'rateLimit' : 100,    # In ms
            'options' : {
                'defaultType': 'swap'            }
        }

        exchange : Exchange = binance(param) # type: ignore
        normalized_symbols = [ 'BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT' ]
        results = fetch_funding_rate(
            exchange=exchange,
            normalized_symbols=normalized_symbols,
            start_ts=start_date.timestamp(),
            end_ts=end_date.timestamp()
        )
        assert(len(results)==3)
        for ticker in normalized_symbols:
            assert(ticker in results)
            assert(isinstance(results[ticker], pd.DataFrame))
            assert(results[ticker].shape[0]>=NUM_DAYS*3)

    def test_fetch_candles_futubull(self):
        # You need Futu OpenD running and you need entitlements
        end_date : datetime = datetime.today()
        start_date : datetime = end_date - timedelta(days=365*3)

        params : Dict = {
            'trdmarket' : TrdMarket.HK,
            'security_firm' : SecurityFirm.FUTUSECURITIES,
            'market' : Market.HK, 
            'security_type' : SecurityType.STOCK,
            'daemon' : {
                'host' : '127.0.0.1',
                'port' : 11111
            }
        }
        exchange = Futubull(params)
        
        symbol = "HK.00700"
        pd_candles: Union[pd.DataFrame, None] = fetch_candles(
                start_ts=int(start_date.timestamp()),
                end_ts=int(end_date.timestamp()),
                exchange=exchange,
                normalized_symbols=[ symbol ],
                candle_size='1d'
            )[symbol]

        assert pd_candles is not None

        if pd_candles is not None:
            assert len(pd_candles) > 0, "No candles returned."
            expected_columns = {'exchange', 'symbol', 'timestamp_ms', 'open', 'high', 'low', 'close', 'volume', 'datetime_utc', 'datetime', 'year', 'month', 'day', 'hour', 'minute', 'week_of_month', 'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr'}
            assert set(pd_candles.columns) >= expected_columns, "Missing expected columns."
            assert pd_candles['timestamp_ms'].notna().all(), "timestamp_ms column contains NaN values."
            assert pd_candles['timestamp_ms'].is_monotonic_increasing, "Timestamps are not in ascending order."
        
