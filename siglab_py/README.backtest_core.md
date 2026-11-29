Example to run back tests:

	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2026-01-01 --num_days 328 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent -1.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2025-01-01 --num_days 365 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent 3.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2024-01-01 --num_days 365 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent 3.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2023-01-01 --num_days 365 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent 3.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2022-01-01 --num_days 365 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent 3.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2021-01-01 --num_days 365 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent 3.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
	
Notes:
1. Separate process for each year. Advantages?
	- take adventage of multi-core machines
	- avoid loading too much history per process
	- if error in one, that one process fail. The rest of the batch survive so you don't need regenerate the whole batch. Trade csv generated at end of process.
	
2. Arguments
	--exchange_name: Exchange name, example binance, polygonio
	--api_key: For crypto CEX, there's no api_key. However for 3rd party market data provider such as polygonio, you need pass API key
	--white_list_tickers: ticker to trade
	--block_entries_on_impacting_ecoevents: Block entries before and after economic prints?
	--start_date: back test start date, format yyyy-MM-dd
			If you're sourcing from crypto CEX like binance:
			For BTC/ETH/SOL majors, history is far back beore 2020.
			For newer ALTS like HYPE, listing date was 2025-05-30
			For RWA XAU, listing date was 2025-12-11
			For RWA XAG, listing date was 2026-01-07
			For RWA SNDK, listing date was 2026-04-07
		So check listing dates before configure --start_date
		
	--num_days: back test duration
	--tp_min_percent: TP min threshold before trailing stop 'calc_eff_trailing_sl' is activated. Note once calc_eff_trailing_sl activated, you're protected from SL. So hit ratio very sensitive to --tp_min_percent
	--tp_max_percent: How deep you can TP is capped by --tp_max_percent
	sl_hard_percent: Hard stop threshold in percent
	--some_multiples: This is up for individual back test how this is interpreted
	--commission_bps: Commision (one way) in bps. For crypto, it's generally ~ 5 bps for retails. Slippage is separate param 'slippage_cost_bps' (Not passed in via parseargs, change in strategy file directly). For tradfi futures, ~ 15 bps one way.
    --verbosity: backtest_core logs a line reporting total. Default 10000 which is not verbose at all. The purpose is to minimize terminal output. 
        For humans managed back tests, you probably want more frequent updates, set --verbosity to 100.
        For AI agents managed back tests, you probably want safe token, set --verbosity to 10000.
        

3. Terminal output

    C:\dev\siglab\siglab_py\backtests>python macd_crosses_targets_from_level_15m_tc.py --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2026-01-01 --num_days 328 --some_multiples 3.50 --tp_min_percent 1.50 --tp_max_percent -1.00 --sl_hard_percent 2.00 --commission_bps 5 --verbosity 10000
    2026-11-29 23:02:50,515 #algo_params: 1
    2026-11-29 23:02:50,545 hi_sliding_window: 1h-3-1h
    2026-11-29 23:02:50,546 lo_sliding_window: 15m-5-15m
    2026-11-29 23:02:50,546 reference_ticker: ETH/USDT:USDT, target_candle_file_name_fast: C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_fast_candles_2026-04-07-00-00-00_2026-11-23-00-40-00_1d.csv, target_candle_file_name_slow: C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_slow_candles_2026-04-07-00-00-00_2026-11-23-00-40-00_1d.csv, reference_candles_file: ---
    C:\Users\???\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
    num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
    C:\Users\\???\\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
    num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
    2026-11-29 23:02:50,599 Reference candles w/TA ETH/USDT:USDT loaded from target_candle_ta_file_name_slow: C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_slow_candles_ta_2026-04-07-00-00-00_2026-11-23-00-40-00_1d.csv, target_candle_ta_file_name_slow: C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_slow_candles_ta_2026-04-07-00-00-00_2026-11-23-00-40-00_1d.csv
    C:\Users\\???\\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
    num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
    2026-11-29 23:02:52,398 pd_hi_candles with TA ETH/USDT:USDT (5600, 177) loaded from C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_candles_ta_2026-04-06-23-40-00_2026-11-23-00-00-00_1h.csv
    2026-11-29 23:02:53,268 pd_lo_candles with TA ETH/USDT:USDT (22088, 177) loaded from C:\dev\sigstrats\backtests\cache\ETHUSDT_USDT_candles_ta_2026-04-06-23-40-00_2026-11-23-00-00-00_15m.csv
    2026-11-29 23:02:53,269 Start run_scenario
    2026-11-29 23:02:53,269 start_date: 2026-04-07 00:00:00 to end_date: 2026-11-23 00:00:00
    ...
    2026-11-29 23:08:12,364 param_id: 0, binance-ZEC/USDT:USDT i: 10000 2026-07-20 03:30:00, # trades: 102, current_position_usdt: 0, equity: 110526.85, unrealized_pnl_live: -770.41, loss_hard: 1.093706601338189, running_sl_percent_hard: 1.0
    2026-11-29 23:16:55,899 param_id: 0, binance-ZEC/USDT:USDT i: 20000 2026-11-01 07:30:00, # trades: 196, current_position_usdt: 0, equity: 134692.15, unrealized_pnl_live: 636.44, loss_hard: ---, running_sl_percent_hard: 1.0
    ...
    2026-11-29 23:19:40,121 Backtest done in 1009sec over 1 scenario's with start_date 2026-04-07 00:00:00 over 1 exchange(s) and 1 tickers.
    2026-11-29 23:19:40,121 *** Best result realized_pnl: 35278.16900086946
    2026-11-29 23:19:40,122 {
        "initial_cash": 100000,
        "entry_percent_initial_cash": 70,
        "strategy_mode": "long_short",
        ... other strategy parameters ...
        "realized_pnl": 35278.16900086946,      <-- Tells you if your strategy is making money or not.
        "total_commission": 7714.674617416378,
        "hit_ratio": 0.5636363636363636,
        "num_tp": 62,
        "num_sl": 48,
        "num_hc": 0,
        "num_entry": 110,
        "data_fetch_elapsed_ms": 2723.3572006225586,
        "scenario_elapsed_ms": 1006849.9827384949,
        "num_exceptions": 0
    }
    2026-11-29 23:19:40,180 Trade extract: backtest_macd_crosses_strategy_15m_tc_20260407_ETHUSDTUSDT_trades.csv    <-- Trade extract csv

    Basic strategy tuning:
        In this example, hit ratio 0.5636 (~ 56%) means you TP more often than SL. It's about balanced as it's near 50%.
        So you may try increase --tp_min_percent by 0.1% for example. What you **wish** to see is realized_pnl increase significantly while hit_ratio hold around 50-56%.
        This is basically Parameter Brute Forcing, sometimes you may decent TP/SL targets brute forcing. Other times, you don't.