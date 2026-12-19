import unittest
from typing import List
from pathlib import Path

from util.analytic_util import compute_volume_profile, compute_value_area, compute_candles_stats, lookup_fib_target, evaluate_trading_context

import pandas as pd

'''
Manual checks against for example Tradingview here: \siglab\siglab_py\tests\manual
'''

# @unittest.skip("Skip all integration tests.")
class AnalyticUtilTests(unittest.TestCase):

    def test_compute_volume_profile(self):
        '''
        Folder structure:
            \ siglab
                \ siglab_py	<-- python project root
                    \ sigab_py
                        __init__.py
                        \ util
                            __init__.py
                            market_data_util.py
                        \ tests
                            \ unit
                                __init__.py
                                analytic_util_tests.py <-- Tests here
                            
                \ siglab_rs <-- Rust project root
                \ data	 <-- Data files here!
        '''
        data_dir = Path(__file__).parent.parent.parent.parent / "data"
        csv_path = data_dir / "sample_btc_candles.csv"
        pd_candles : pd.DataFrame = pd.read_csv(csv_path)

        level_granularity = 0.1
        volume_profile = compute_volume_profile(
            pd_candles = pd_candles,
            level_granularity = 0.1, # i.e. 10%
            ohlc = 'close' # Compute volume profile from 'close' prices? Permissible values: open, high, low, close
        )

        for bucket in volume_profile:
            assert('min' in bucket)
            assert('max' in bucket)
            assert('up_volume' in bucket)
            assert('down_volume' in bucket)
            assert('volume' in bucket)
            assert('bucket_key' in bucket)
            assert('local_maxima' in bucket)
            assert('local_minima' in bucket)

        # See also: https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/manual/volume_profiles.ipynb

    def test_compute_value_area(self):
        data_dir = Path(__file__).parent.parent.parent.parent / "data"
        csv_path = data_dir / "sample_btc_candles.csv"
        pd_candles : pd.DataFrame = pd.read_csv(csv_path)

        level_granularity = 0.1
        volume_profile = compute_volume_profile(
            pd_candles = pd_candles,
            level_granularity = 0.1, # i.e. 10%
            ohlc = 'close' # Compute volume profile from 'close' prices? Permissible values: open, high, low, close
        )

        va = compute_value_area(volume_profile, value_area_pct=0.70)
        assert('vah' in va)
        assert('val' in va)
        assert('va_mid' in va)
        assert('vah_bucket' in va)
        assert('val_bucket' in va)

    def test_compute_candle_stats(self):
        '''
        Folder structure:
            \ siglab
                \ siglab_py	<-- python project root
                    \ sigab_py
                        __init__.py
                        \ util
                            __init__.py
                            market_data_util.py
                        \ tests
                            \ unit
                                __init__.py
                                analytic_util_tests.py <-- Tests here
                            
                \ siglab_rs <-- Rust project root
                \ data	 <-- Data files here!
        '''
        data_dir = Path(__file__).parent.parent.parent.parent / "data"
        csv_path = data_dir / "sample_btc_candles.csv"
        pd_candles : pd.DataFrame = pd.read_csv(csv_path)
        compute_candles_stats(
            pd_candles=pd_candles,
            boillenger_std_multiples=2,
            sliding_window_how_many_candles=20,
            pypy_compat=True # Slopes calculation? Set pypy_compat to False
        )

        expected_columns = [
            'exchange', 'symbol', 'timestamp_ms', 
            'open', 'high', 'low', 'close', 'volume', 'datetime', 'datetime_utc', 
            'year', 'month', 'day', 'hour', 'minute', 'dayofweek', 'week_of_month', 
            'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr', 
            'pct_chg_on_close', 
            'apac_session_open', 'apac_session_close', 'emea_session_open', 'emea_session_close', 'amer_session_open', 'amer_session_close', 
            'apac_session_high', 'emea_session_high', 'amer_session_high', 'apac_session_low', 'emea_session_low', 'amer_session_low',
            'apac_continuation_bps', 'emea_continuation_bps', 'amer_continuation_bps',
            'close_bucket', 
            'candle_height', 'candle_body_height', 'candle_height_bps', 'candle_body_height_bps', 'ema_candle_body_height_bps', 'ema_candle_body_height_bps_std', 
            'is_green', 'pct_change_close', 
            'sma_short_periods', 'sma_long_periods', 'ema_short_periods', 'ema_long_periods', 'ema_close', 'distance_from_ema_bps', 'ema_distance_from_ema_bps', 'distance_from_ema_trend', 'distance_from_ema_bps_bucket', 
            'counter_trend_candle_height_bps', 'counter_trend_candle_body_height_bps', 
            'std', 'std_percent', 
            'volume_ema',
            'vwap_short_periods', 'vwap_long_periods', 
            'candle_height_percent', 'candle_body_height_percent', 
            'wig_ratio_pct', 'ema_wig_ratio_pct', 
            'log_return', 
            'interval_hist_vol', 'annualized_hist_vol', 
            'chop_against_ema', 'ema_volume_short_periods', 'ema_volume_long_periods', 'ema_cross', 'ema_cross_last', 'ema_bullish_cross_last_id', 'ema_bearish_cross_last_id', 'num_ema_cross', 'max_short_periods', 'max_long_periods', 'idmax_short_periods', 'idmax_long_periods', 'min_short_periods', 'min_long_periods', 'idmin_short_periods', 'idmin_long_periods', 'max_candle_body_height_percent_long_periods', 'idmax_candle_body_height_percent_long_periods', 'min_candle_body_height_percent_long_periods', 'idmin_candle_body_height_percent_long_periods', 'price_swing_short_periods', 'price_swing_long_periods', 'trend_from_highs_long_periods', 'trend_from_lows_long_periods', 'trend_from_highs_short_periods', 'trend_from_lows_short_periods',
            'h_l', 'h_pc', 'l_pc', 'tr', 'atr', 'atr_avg_short_periods', 'atr_avg_long_periods', 'atr_bps', 'atr_avg_short_periods_bps', 'atr_avg_long_periods_bps', 'r_up', 'r_down', 'atr_up', 'atr_down', 'atr_up_bps', 'atr_down_bps', 
            'adx',
            'candle_class', 'choppiness_index', 'choppiness_index_up', 'choppiness_index_down', 'ema_choppiness_index', 'ema_choppiness_index_up', 'ema_choppiness_index_down', 
            'hurst_exp', 
            'boillenger_upper', 'boillenger_lower', 'boillenger_channel_height', 'boillenger_upper_agg', 'boillenger_lower_agg', 'boillenger_channel_height_agg', 
            'aggressive_up', 'aggressive_up_index', 'aggressive_up_candle_height', 'aggressive_up_candle_high', 'aggressive_up_candle_low', 'aggressive_down', 'aggressive_down_index', 'aggressive_down_candle_height', 'aggressive_down_candle_high', 'aggressive_down_candle_low', 'fvg_low', 'fvg_high', 'fvg_gap', 'fvg_mitigated', 
            'close_delta', 'close_delta_percent', 
            'up', 'down', 'rsi', 'rsi_bucket', 'ema_rsi', 'rsi_max', 'rsi_idmax', 'rsi_min', 'rsi_idmin', 'rsi_trend', 'rsi_trend_from_highs', 'rsi_trend_from_lows', 'rsi_divergence', 'typical_price', 'money_flow', 'money_flow_positive', 'money_flow_negative', 'positive_flow_sum', 'negative_flow_sum', 'money_flow_ratio', 'mfi', 'mfi_bucket', 
            'macd', 'signal', 'macd_minus_signal', 'macd_cross', 'macd_bullish_cross_last_id', 'macd_bearish_cross_last_id', 'nums_intervals_since_last_cross', 'macd_cross_last', 'macd_cross_open', 'macd_cross_move_bps', 'macd_segment_id', 'macd_divergence', 
            'fib_0.618_short_periods', 'fib_0.618_long_periods', 'gap_close_vs_ema', 'gap_close_vs_ema_percent', 'close_above_or_below_ema', 'close_vs_ema_inflection'
        ]
        missing_columns = [ expected for expected in expected_columns if expected not in pd_candles.columns.to_list() ]
        unexpected_columns = [ actual for actual in pd_candles.columns.to_list() if actual not in expected_columns ]

        assert(not missing_columns)
        assert(not unexpected_columns)

    def test_evaluate_trading_context(self):
            '''
            Folder structure:
                \ siglab
                    \ siglab_py	<-- python project root
                        \ sigab_py
                            __init__.py
                            \ util
                                __init__.py
                                market_data_util.py
                            \ tests
                                \ unit
                                    __init__.py
                                    analytic_util_tests.py <-- Tests here
                                
                    \ siglab_rs <-- Rust project root
                    \ data	 <-- Data files here!
            '''
            data_dir = Path(__file__).parent.parent.parent.parent / "data"
            csv_path = data_dir / "sample_btc_candles.csv" # hourly bars
            pd_candles : pd.DataFrame = pd.read_csv(csv_path)
            trading_context = evaluate_trading_context(
                 pd_candles=pd_candles,
                 sliding_window_how_many_candles=24*7,  # 7 days (one week)
                 volume_profile_1_num_intervals=24*7, # one week
                 volume_profile_2_num_intervals=24*30, # one month
                 volume_profile_3_num_intervals=24*30*3, # three months
                 value_area_pct=0.7
            )
            assert(trading_context is not None)
            assert('adx' in trading_context)
            assert('atr_bps' in trading_context)
            assert('volume_profiles' in trading_context)
            assert('1' in trading_context['volume_profiles'])
            assert('2' in trading_context['volume_profiles'])
            assert('3' in trading_context['volume_profiles'])
            assert('evaluation_timestamp_ms' in trading_context)

    def test_lookup_fib_target(self):
        data_dir = Path(__file__).parent.parent.parent.parent / "data"
        csv_path = data_dir / "sample_btc_candles.csv"
        pd_candles : pd.DataFrame = pd.read_csv(csv_path)
        target_fib_level : float = 0.618
        compute_candles_stats(
            pd_candles=pd_candles,
            boillenger_std_multiples=2,
            sliding_window_how_many_candles=20,
            target_fib_level=target_fib_level,
            pypy_compat=True # Slopes calculation? Set pypy_compat to False
        )

        last_row = pd_candles.iloc[-1]
        result = lookup_fib_target(
            row=last_row, 
            pd_candles=pd_candles,
            target_fib_level=target_fib_level
            )
        if result:
            assert(result['short_periods']['min']<result['short_periods']['fib_target']<result['short_periods']['max'])
            assert(result['long_periods']['min']<result['long_periods']['fib_target']<result['long_periods']['max'])
        

