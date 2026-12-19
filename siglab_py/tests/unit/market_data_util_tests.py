import unittest
from datetime import datetime, timedelta, timezone
from typing import Union
import json
from pathlib import Path

import pandas as pd
import numpy as np

from util.market_data_util import *

from futu import *


# @unittest.skip("Skip all integration tests.")
class MarketDataUtilTests(unittest.TestCase):
    def test_timestamp_to_week_of_month(self):
        test_timestamps = [
            1672531200000,  # 2023-01-01 (Week 0)
            1673136000000,  # 2023-01-08 (Week 1)
            1673740800000,  # 2023-01-15 (Week 2)
            1674345600000,  # 2023-01-22 (Week 3)
            1674950400000,  # 2023-01-29 (Week 4)
            1675468800000,  # 2023-02-01 (Week 0)
            1676073600000,  # 2023-02-08 (Week 1)
            1676678400000,  # 2023-02-15 (Week 2)
            1677283200000,  # 2023-02-22 (Week 3)
            1677888000000,  # 2023-03-01 (Week 0)
        ]

        expectations = [0, 1, 2, 3, 4, 0, 1, 2, 3, 0]
        
        for i, ts in enumerate(test_timestamps):
            expectation = expectations[i]
            actual = timestamp_to_week_of_month(ts)
            assert expectation == actual, f"Test failed for timestamp {ts}. Expected: {expectation}, Actual: {actual}"
            
    def test_timestamp_to_active_trading_regions(self):
        test_timestamps = [
            1672531200000,  # 2023-01-01 00:00:00 UTC (APAC)
            1672563600000,  # 2023-01-01 09:00:00 UTC (APAC, EMEA)
            1672574400000,  # 2023-01-01 12:00:00 UTC (EMEA)
            1672588800000,  # 2023-01-01 16:00:00 UTC (EMEA, AMER)
            1672599600000,  # 2023-01-01 19:00:00 UTC (AMER)
            1672610400000,  # 2023-01-01 22:00:00 UTC (APAC)
        ]

        expectations = [ ['APAC'], ['APAC', 'EMEA'], ['EMEA'], ['EMEA','AMER'], ['AMER'], ['APAC']]

        i = 0
        for ts in test_timestamps:
            expectation = expectations[i]
            actual = timestamp_to_active_trading_regions(ts)
            assert(expectation==actual)
            i+=1
        
    def test_session_high_low_freeze_after_close(self):
        '''
        Regression for *_session_high/low, they are NOT a sliding window.
            inside a session     : running extreme of the CURRENT session, lagged 1 bar (no lookahead)
            1st bar of a session : NaN - it cannot know its own session yet, and it must not inherit
                                   the level of the session that just closed
            after the close      : the completed session extreme, FROZEN until the next session opens

        The old rolling(12h) implementation broke both ends for APAC, whose session is 13h long while
        consecutive APAC sessions are only 11h apart: by the time the session closed, the window had
        already dropped the session's first hour, and when the next session opened the window still
        contained the last hour of the previous one.
        '''
        CANDLE_SIZE_MINUTES : int = 15  # Same interval the bug was observed on. It matters: a 13h APAC session is
                                        # 52 x 15m bars, well past a 48-bar (12h) window, so the old rolling window lost
                                        # the session's first hour. On 1h candles the session is only 13 bars against a
                                        # 12-bar window and the loss is invisible - that is why this test uses 15m.
        BASE_UTC : datetime = datetime(2026, 11, 17, 0, 0, tzinfo=timezone.utc)

        def _ts(day_offset : int, hour : int, minute : int = 0) -> int:
            '''Timestamp of (2026-11-17 00:00 UTC + day_offset days), at the given UTC hour:minute. Winter session hours: APAC 21..9, EMEA 8..16, AMER 14..21'''
            return int((BASE_UTC + timedelta(days=day_offset, hours=hour, minutes=minute)).timestamp() * 1000)

        NUM_INTERVALS : int = 3 * 24 * 60 // CANDLE_SIZE_MINUTES
        INTERVAL_MS : int = CANDLE_SIZE_MINUTES * 60 * 1000

        APAC_OPEN : int = _ts(1, 21, 0)   # 2026-11-18 21:00 UTC, APAC opens
        APAC_LAST : int = _ts(2, 9, 45)   # 2026-11-19 09:45 UTC, APAC closes (last APAC bar)
        PREVIOUS_APAC_HIGH_AT : int = _ts(1, 9, 0)  # inside the PREVIOUS APAC session AND inside a 12h window at the next open
        MID_SESSION_HIGH_AT : int = _ts(2, 3, 0)

        PREVIOUS_APAC_HIGH : float = 777.0    # belongs to the PREVIOUS APAC session, must not leak forward
        FIRST_HOUR_HIGH : float = 999.0       # set in the APAC session's very own 1st bar
        MID_SESSION_HIGH : float = 990.0      # lower high, set later in that same session
        FIRST_HOUR_LOW : float = 1.0

        pd_candles = pd.DataFrame([
            {
                'exchange' : 'test',
                'symbol' : 'TEST/USDT',
                'timestamp_ms' : _ts(0, 0) + i * INTERVAL_MS,
                'open' : 100.0,
                'high' : 100.5,
                'low' : 99.5,
                'close' : 100.0,
                'volume' : 1.0
            } for i in range(NUM_INTERVALS)
        ])

        pd_candles.loc[pd_candles['timestamp_ms']==PREVIOUS_APAC_HIGH_AT, 'high'] = PREVIOUS_APAC_HIGH
        pd_candles.loc[pd_candles['timestamp_ms']==APAC_OPEN, 'high'] = FIRST_HOUR_HIGH
        pd_candles.loc[pd_candles['timestamp_ms']==APAC_OPEN, 'low'] = FIRST_HOUR_LOW
        pd_candles.loc[pd_candles['timestamp_ms']==MID_SESSION_HIGH_AT, 'high'] = MID_SESSION_HIGH

        timestamp_to_datetime_cols(pd_candles=pd_candles, validation_max_gaps=None)

        def _level(reg : str, col : str, timestamp_ms : int) -> float:
            row = pd_candles[pd_candles['timestamp_ms']==timestamp_ms]
            assert row.shape[0]==1, f"expected exactly 1 candle at {timestamp_ms}, got {row.shape[0]}"
            return float(row[f'{reg}_session_{col}'].iloc[0])

        # 1) The session open knows nothing yet - in particular it must not inherit 777.0 from the session that just closed
        assert pd.isna(_level('apac','high',APAC_OPEN)), "apac_session_high leaked the previous APAC session"
        assert pd.isna(_level('apac','low',APAC_OPEN)), "apac_session_low leaked the previous APAC session"

        # 2) The running value picks up the session's own first bar
        assert _level('apac','high',APAC_OPEN+INTERVAL_MS)==FIRST_HOUR_HIGH
        assert _level('apac','low',APAC_OPEN+INTERVAL_MS)==FIRST_HOUR_LOW

        # 3) Still there on the session's LAST bar - the first hour must not have slid out of a 12h window
        assert _level('apac','high',APAC_LAST)==FIRST_HOUR_HIGH, "apac_session_high lost its first hour"
        assert _level('apac','low',APAC_LAST)==FIRST_HOUR_LOW, "apac_session_low lost its first hour"

        # 4) Frozen after the close, all the way to the next session open (APAC reopens 2026-11-19 21:00)
        for hour in [10, 12, 14, 16, 18, 20]:
            assert _level('apac','high',_ts(2,hour,0))==FIRST_HOUR_HIGH, f"apac_session_high not frozen at 2026-11-19 {hour}:00"
            assert _level('apac','low',_ts(2,hour,0))==FIRST_HOUR_LOW, f"apac_session_low not frozen at 2026-11-19 {hour}:00"

        # 5) Same guarantees for all three regions, stated generically:
        #    one value per flat stretch, equal to the COMPLETED session extreme, and blank at every session open
        for reg in ['apac', 'emea', 'amer']:
            trading_hr_flag = pd_candles[f'{reg}_trading_hr'].astype(bool)
            session_id = (trading_hr_flag != trading_hr_flag.shift(fill_value=False)).cumsum().where(trading_hr_flag)
            session_start = trading_hr_flag & ~trading_hr_flag.shift(1, fill_value=False)
            outside_session = ~trading_hr_flag
            for col, agg_fn in (('high','max'), ('low','min')):
                level = pd_candles[f'{reg}_session_{col}']
                completed_extreme = pd_candles[col].where(trading_hr_flag).groupby(session_id).transform(agg_fn)
                assert level[session_start].isna().all(), f"{reg}_session_{col} is not blank at a session open"
                num_distinct_per_flat_stretch = level[outside_session].groupby(session_id.ffill()[outside_session]).nunique(dropna=True)
                assert (num_distinct_per_flat_stretch<=1).all(), f"{reg}_session_{col} kept changing after the session closed"
                level_diff = (level[outside_session] - completed_extreme.ffill()[outside_session]).abs()
                assert (level_diff.dropna()<=1e-9).all(), f"{reg}_session_{col} is not the completed session extreme after the close"

    def test_session_continuation_bps(self):
        '''
        apac/emea/amer_continuation_bps: look-back on the chain AMER -> APAC -> EMEA -> AMER.
            * magnitude : how many bps the session itself moved = (session_close - session_open) / session_open * 10000
            * sign      : + (Trend Continuation) if the session moved the SAME way as the prior link in the chain,
                          - (Mean ReVersion / fade) if it moved the opposite way
            * reported on the session's LAST bar and frozen after the close, blank while the session is still open
            * a flat prior session (0 bps) has no direction -> continuation is 0
        '''
        BASE_UTC : datetime = datetime(2026, 11, 17, 0, 0, tzinfo=timezone.utc)
        NUM_BARS : int = 4 * 24   # 4 days of 1h bars. Winter session hours (UTC): APAC 21..9, EMEA 8..16, AMER 14..21

        def _ts(day_offset : int, hour : int) -> int:
            return int((BASE_UTC + timedelta(days=day_offset, hours=hour)).timestamp() * 1000)

        # per-bar return chosen so each session has its own steady direction:
        #   APAC (21..9)  : hours 21..7 up (+0.001), hours 8, 9 down (-0.001) => up session  (~ +90 bps)
        #   EMEA (8..16)  : hours 8..13 down (-0.001), hours 14..16 up (+0.001) => down session (~ -30 bps)
        #   AMER (14..21) : hours 14..21 up (+0.001) => up session (~ +80 bps)
        def _bar_return(utc_hour : int) -> float:
            return -0.001 if 8 <= utc_hour <= 13 else 0.001

        rows = []
        price : float = 100.0
        for i in range(NUM_BARS):
            bar_open : float = price
            price = price * (1 + _bar_return((BASE_UTC + timedelta(hours=i)).hour))
            rows.append({
                'exchange' : 'test',
                'symbol' : 'TEST/USDT',
                'timestamp_ms' : int((BASE_UTC + timedelta(hours=i)).timestamp() * 1000),
                'open' : bar_open,
                'high' : max(bar_open, price),
                'low' : min(bar_open, price),
                'close' : price,
                'volume' : 1.0
            })
        pd_candles = pd.DataFrame(rows)

        timestamp_to_datetime_cols(pd_candles=pd_candles, validation_max_gaps=None)
        pd_candles = append_session_open_close_cols(pd_candles=pd_candles)
        pd_candles = append_session_continuation_cols(pd_candles=pd_candles)

        def _bar(timestamp_ms : int) -> pd.Series:
            row = pd_candles[pd_candles['timestamp_ms']==timestamp_ms]
            assert row.shape[0]==1, f"expected exactly 1 candle at {timestamp_ms}, got {row.shape[0]}"
            return row.iloc[0]

        def _session_move_bps(session_open_ts : int, session_last_ts : int) -> float:
            return float((_bar(session_last_ts)['close'] - _bar(session_open_ts)['open']) / _bar(session_open_ts)['open'] * 10000)

        def _continuation(reg : str, timestamp_ms : int) -> float:
            return float(_bar(timestamp_ms)[f'{reg}_continuation_bps'])

        amer_day0_move = _session_move_bps(_ts(0,14), _ts(0,21))   # 2026-11-17 14:00 -> 21:00
        apac_day1_move = _session_move_bps(_ts(0,21), _ts(1,9))    # 2026-11-17 21:00 -> 2026-11-18 09:00
        emea_day1_move = _session_move_bps(_ts(1,8), _ts(1,16))    # 2026-11-18 08:00 -> 16:00
        amer_day1_move = _session_move_bps(_ts(1,14), _ts(1,21))   # 2026-11-18 14:00 -> 21:00
        assert amer_day0_move > 0 and apac_day1_move > 0 and emea_day1_move < 0 and amer_day1_move > 0

        # APAC continued AMER (both up) -> TC, + own move (positive)
        assert abs(_continuation('apac', _ts(1,9)) - apac_day1_move) < 1e-9
        assert _continuation('apac', _ts(1,9)) > 0
        # EMEA faded APAC (APAC up, EMEA down) -> MV, - own move (own move is negative, prior sign is +)
        assert abs(_continuation('emea', _ts(1,16)) - emea_day1_move) < 1e-9
        assert _continuation('emea', _ts(1,16)) < 0
        # AMER faded EMEA (EMEA down, AMER up) -> MV, - own move (positive own move flipped to negative)
        assert abs(_continuation('amer', _ts(1,21)) + amer_day1_move) < 1e-9
        assert _continuation('amer', _ts(1,21)) < 0

        # blank at the session's own open and while the session is still running (the session close is not known yet)
        for reg, session_open_ts, mid_session_ts in (
            ('apac', _ts(1,21), _ts(2,3)),
            ('emea', _ts(1,8), _ts(1,12)),
            ('amer', _ts(1,14), _ts(1,18)),
        ):
            assert pd.isna(_continuation(reg, session_open_ts)), f"{reg}_continuation_bps is populated at the session open"
            assert pd.isna(_continuation(reg, mid_session_ts)), f"{reg}_continuation_bps is populated before the session closed"

        # frozen after the close, until that region's next session opens
        for hour in [10, 12, 15, 18, 20]:
            assert _continuation('apac', _ts(1,hour)) == _continuation('apac', _ts(1,9)), f"apac_continuation_bps not frozen at 2026-11-18 {hour}:00"
        for hour in [17, 20, 23]:
            assert _continuation('emea', _ts(1,hour)) == _continuation('emea', _ts(1,16)), f"emea_continuation_bps not frozen at 2026-11-18 {hour}:00"
        assert _continuation('emea', _ts(2,3)) == _continuation('emea', _ts(1,16)), "emea_continuation_bps not frozen overnight"
        for hour in [22, 23]:
            assert _continuation('amer', _ts(1,hour)) == _continuation('amer', _ts(1,21)), f"amer_continuation_bps not frozen at 2026-11-18 {hour}:00"
        assert _continuation('amer', _ts(2,3)) == _continuation('amer', _ts(1,21)), "amer_continuation_bps not frozen overnight"

        # first APAC session in the data has no closed AMER session to reference yet -> blank
        assert pd.isna(_continuation('apac', _ts(0,21))), "apac_continuation_bps is populated before AMER closed"

        # a flat prior session (0 bps) has no direction: continuation is 0, not a sign flip on noise
        pd_flat = pd.DataFrame({
            'apac_session_open' : [100.0, 100.0], 'apac_session_close' : [np.nan, 101.0],
            'emea_session_open' : [100.0, 100.0], 'emea_session_close' : [np.nan, np.nan],
            'amer_session_open' : [100.0, 100.0], 'amer_session_close' : [100.0, 100.0],
        })
        append_session_continuation_cols(pd_candles=pd_flat)
        assert pd.isna(pd_flat['apac_continuation_bps'].iloc[0])
        assert pd_flat['apac_continuation_bps'].iloc[1] == 0.0

        # snapshot at the session's close: a prior session that closes LATER in the gap must not flip the held value.
        # Real case: DST moves AMER's last bar from 21:00 to 20:00 UTC while APAC closed at 09:00.
        pd_snapshot = pd.DataFrame({
            'apac_session_open' : [100.0, 100.0, 100.0, 100.0],
            'apac_session_close' : [101.0, 101.0, 101.0, np.nan],   # APAC closes on row 0, next APAC session opens on row 3
            'emea_session_open' : [100.0]*4, 'emea_session_close' : [np.nan]*4,
            'amer_session_open' : [100.0]*4,
            'amer_session_close' : [98.0, 102.0, 102.0, 102.0],     # AMER was DOWN (-200 bps) at APAC close, closes UP (+200 bps) at row 1
        })
        append_session_continuation_cols(pd_candles=pd_snapshot)
        apac_continuation = pd_snapshot['apac_continuation_bps']
        assert abs(apac_continuation.iloc[0] + 100.0) < 1e-9, "APAC +100 bps against a down AMER (-200 bps) must be -100 bps (fade)"
        assert apac_continuation.iloc[1] == apac_continuation.iloc[0], "held value flipped when AMER closed up during the gap"
        assert apac_continuation.iloc[2] == apac_continuation.iloc[0], "held value changed inside the gap"
        assert pd.isna(apac_continuation.iloc[3]), "value is not blank at the next APAC session open"

    def test_ticker_change_map_util(self):
        '''
        Example OKX managers decide to give work to customers https://www.okx.com/help/okx-will-rename-xautusdt-perpetual-to-xauusdt-perpetual
            OKX to rename XAUTUSDT perpetual to XAUUSDT perpetual📣 

                🗓 8:05 am on Jan 15, 2026 (UTC)    --> Timestamp in sec: 1768464300
                1️⃣Trading of XAUTUSDT perpetual will be suspended from 8:05 am to 8:25 am on Jan 15, 2026 (UTC)
                2️⃣Following aspects may also be affected:
                • Margin requirements (if you are using PM mode to trade this perpetual)
                • Index & funding fee
                • Trading bots & strategy orders
                • OpenAPI & WebSocket
        '''
        ticker_change_map_file : str = 'ticker_change_map.json'

        ticker_change_map : List[Dict[str, Union[str, int]]] = [
            {
                'new_ticker' : 'XAU/USDT:USDT',
                'old_ticker' : 'XAUT/USDT:USDT',
                'cutoff_ms' : 1768464300000
            }
        ]

        ticker : str = 'XAU/USDT:USDT'
        old_ticker : Union[None, str] = get_old_ticker(ticker, ticker_change_map)
        mapping : Union[None, Dict[str, Union[str, int]]] = get_ticker_map(ticker, ticker_change_map)
        assert(old_ticker)
        self.assertEqual(old_ticker, "XAUT/USDT:USDT")
        assert(mapping)

        ticker : str = '???/USDT:USDT'
        old_ticker = get_old_ticker(ticker, ticker_change_map)
        self.assertIsNone(old_ticker)

        '''
        with open(ticker_change_map_file, 'w', encoding='utf-8') as f:
            json.dump(ticker_change_map, f, indent=2)

        with open(ticker_change_map_file, 'r', encoding='utf-8') as f:
            ticker_change_map_from_disk : List[Dict[str, Union[str, int]]] = json.load(f)
        '''

            