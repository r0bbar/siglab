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
	--block_entries_on_impacting_ecoevents: Block entries before and after economic prints? Default N.
	--num_intervals_current_ecoevents: # intervals to block ahead and immediate after economic/macro events/prints. For example FEDs rates decision.
		Note: if lo intervals is 15m and num_intervals_current_ecoevents==12 (i.e. three hours), backtest_core (also strategy_executor) will block entries:
			a) 12 intervals (three hours) BEFORE the scheduled event
			b) 12/3 = 4 intervals (one hour) immediate AFTER the scheduled event

		Also, you'd need to define 'mapped_event_codes' in your strategy file. Example,
			mapped_event_codes = [ 
				'core_inflation_rate_mom', 'core_inflation_rate_yoy',
				'inflation_rate_mom', 'inflation_rate_yoy', 
				'fed_interest_rate_decision',
				'fed_chair_speech',
				'core_pce_price_index_mom',
				'core_pce_price_index_yoy',
				'unemployment_rate',
				'non_farm_payrolls',
				'gdp_growth_rate_qoq_adv', 
				'gdp_growth_rate_qoq_final', 
				'gdp_growth_rate_yoy'
			]
			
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
	--tp_min_activation_fraction: Optional. Strategy specific. Fraction in (0, 1] multiplied to --tp_min_percent, which on its own can be dynamic, depending on Lambda implementation: allow_entry_final, trailing_stop_threshold_eval. Default 1.0 (i.e. leave --tp_min_percent unchanged)
	--sl_hard_percent: Hard stop threshold in percent
	--some_multiples: This is up for individual back test how this is interpreted
	--hi_stats_computed_over_how_many_candles: sliding window size for pd_hi_candles, default None (i.e. Don't override config from strategy file)
	--lo_stats_computed_over_how_many_candles: sliding window size for pd_lo_candles, default None (i.e. Don't override config from strategy file)
	--commission_bps: Commision (one way) in bps. For crypto, it's generally ~ 5 bps for retails. Slippage is separate param 'slippage_cost_bps' (Not passed in via parseargs, change in strategy file directly). For tradfi futures, ~ 15 bps one way.
    --verbosity: backtest_core logs a line reporting total. Default 10000 which is not verbose at all. The purpose is to minimize terminal output. 
        For humans managed back tests, you probably want more frequent updates, set --verbosity to 100.
        For AI agents managed back tests, you probably want safe token, set --verbosity to 10000.
	--history_buffer_num_days: optional, default 0. If specified backtest_core will move test_fetch_start_date backward in time, to fetch more historical data.
    --backtests_trade_csv_tag: add a tag to trade extract file name, the csv file backtest_core spits out at the end of back test
		trade_extract_filename : str = f"{full_report_name}_{white_list_tickers[0].replace(':','').replace('/','')}_{backtests_trade_csv_tag}trades.csv"
	--backtests_summary_file_name: backtest_core spits out a summary at end of each back test containing hit ratio, pnl, Sharpe ...etc. Default: backtests_summary.json (If existing file found, backtest_core would append to it)

3. Terminal output

    C:\dev\siglab\siglab_py\backtests>python macd_crosses_targets_from_level_15m_tc.py --exchange_name binance --white_list_tickers ETH/USDT:USDT --reference_ticker ETH/USDT:USDT --force_reload N --recompute_ta N --block_entries_on_impacting_ecoevents N --start_date 2026-01-01 --num_days 328 --some_multiples 5 --tp_min_percent 2.00 --tp_max_percent 5.00 --sl_hard_percent 2.00 --verbosity 1000
	2026-11-30 13:30:37,293 #algo_params: 1
	2026-11-30 13:30:37,325 reference_ticker: ETH/USDT:USDT, target_candle_file_name_fast: C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_fast_candles_2026-01-01-00-00-00_2026-11-25-00-40-00_1d.csv, target_candle_file_name_slow: C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_slow_candles_2026-01-01-00-00-00_2026-11-25-00-40-00_1d.csv, reference_candles_file: ---
	C:\Users\norma\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
	  num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
	C:\Users\norma\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
	  num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
	2026-11-30 13:30:37,378 Reference candles w/TA ETH/USDT:USDT loaded from target_candle_ta_file_name_slow: C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_slow_candles_ta_2026-01-01-00-00-00_2026-11-25-00-40-00_1d.csv, target_candle_ta_file_name_slow: C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_slow_candles_ta_2026-01-01-00-00-00_2026-11-25-00-40-00_1d.csv
	C:\Users\norma\AppData\Roaming\Python\Python312\site-packages\siglab_py\util\market_data_util.py:588: UserWarning: Boolean Series key will be reindexed to match DataFrame index.
	  num_rows_with_expected_gap = pd_candles[~pd_candles.timestamp_ms_gap.isna()][pd_candles.timestamp_ms_gap==timestamp_ms_gap_median].shape[0]
	2026-11-30 13:30:39,456 pd_hi_candles with TA ETH/USDT:USDT (7890, 177) loaded from C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_candles_ta_2025-12-31-23-40-00_2026-11-25-00-00-00_1h.csv
	2026-11-30 13:30:40,678 pd_lo_candles with TA ETH/USDT:USDT (31494, 177) loaded from C:\dev\siglab\siglab_py\backtests\cache\ETHUSDT_USDT_candles_ta_2025-12-31-23-40-00_2026-11-25-00-00-00_15m.csv
	2026-11-30 13:30:40,678 Start run_scenario
	2026-11-30 13:30:40,678 start_date: 2026-01-01 00:00:00 to end_date: 2026-11-25 00:00:00
	...
	2026-11-30 13:37:45,803 param_id: 0, binance-ETH/USDT:USDT i: 9000 2026-04-04 17:30:00, # trades: 86, current_position_usdt: 0, equity: 109057.79, unrealized_pnl_live: 435.46, loss_hard: ---, running_sl_percent_hard: 1.0
	2026-11-30 13:38:41,431 param_id: 0, binance-ETH/USDT:USDT i: 10000 2026-04-15 03:30:00, # trades: 100, current_position_usdt: 0, equity: 111966.73, unrealized_pnl_live: 627.85, loss_hard: ---, running_sl_percent_hard: 1.0
	2026-11-30 13:39:42,920 param_id: 0, binance-ETH/USDT:USDT i: 11000 2026-04-25 13:30:00, # trades: 116, current_position_usdt: 0, equity: 115163.46, unrealized_pnl_live: 316.71, loss_hard: ---, running_sl_percent_hard: 0.745567091317699
	2026-11-30 13:40:42,395 param_id: 0, binance-ETH/USDT:USDT i: 12000 2026-05-05 23:30:00, # trades: 118, current_position_usdt: 0, equity: 114473.52, unrealized_pnl_live: -658.68, loss_hard: 0.9311720169594149, running_sl_percent_hard: 0.8828875445186936
	2026-11-30 13:41:45,734 param_id: 0, binance-ETH/USDT:USDT i: 13000 2026-05-16 09:30:00, # trades: 128, current_position_usdt: 0, equity: 113847.55, unrealized_pnl_live: -664.17, loss_hard: 0.9435954343690437, running_sl_percent_hard: 0.8562931005023219
	2026-11-30 13:42:35,990 param_id: 0, binance-ETH/USDT:USDT i: 14000 2026-05-26 19:30:00, # trades: 132, current_position_usdt: 0, equity: 114903.71, unrealized_pnl_live: 581.18, loss_hard: ---, running_sl_percent_hard: 1.0
	...
	2026-11-30 14:01:35,564 Backtest done in 1858sec over 1 scenario's with start_date 2026-01-01 00:00:00 over 1 exchange(s) and 1 tickers.
	2026-11-30 14:01:35,571 *** Best result realized_pnl: 30477.62417482333
	2026-11-30 14:01:35,571 {
		"initial_cash": 100000,
		"entry_percent_initial_cash": 70,	<-- 0.7x leverage
		"strategy_mode": "long_short",
		...
		"sharpe_ratio": 1.59,						<-- Sensitive to algo_param 'return_resample_freq'. Same return series if resampled 'W' much higher than corresponding sharpe if resampled 'D'.
		"max_drawdown": 4.0,						<-- %
		"mean_leverage_percent": 70.01,
		"annualized_return_percent": 27.29,
		"adj_annualized_return_percent": 38.98,		<-- annualised return adjusted to 1x
		"adj_max_drawdown": 5.71,					<-- max drawdown in percentages, adjusted to 1x
		"realized_pnl": 30477.62417482333,			<-- In dollars, with commissions already deducted.
		"total_commission": 9453.224436398772,
		"hit_ratio": 0.6222222222222222,
		"num_tp": 84,
		"num_sl": 51,
		"num_hc": 0,
		"num_entry": 135,
		"data_fetch_elapsed_ms": 3352.9624938964844,
		"scenario_elapsed_ms": 1854886.6140842438,
		"num_exceptions": 0
	}
	2026-11-30 14:01:35,630 Trade extract: backtest_macd_crosses_strategy_15m_tc_20260101_ETHUSDTUSDT_trades.csv

    Basic strategy tuning:
        In this example, hit ratio 0.5636 (~ 56%) means you TP more often than SL. It's about balanced as it's near 50%.
        So you may try increase --tp_min_percent by 0.1% for example. What you **wish** to see is:
			- sharpe_ratio improved
			- max_drawdown decreased
			- adj_annualized_return_percent increased (This is annualised realized_pnl, adjusted to 1x leverage)
			- adj_max_drawdown decreased (This is max_drawdown, adjusted to 1x leverage)
			- hit_ratio hold around 50-56%
			- adj_annualized_return_percent > adj_max_drawdown
		That'd be the ideal scenario.
		
        This is basically Parameter Brute Forcing, sometimes you may find decent TP/SL targets simply by brute forcing, nearer vs longer targets, different sliding window sizes ... etc. Other times, you don't.
		
	Reminder: Sharpe is sensitive to these parameters
		risk_free_rate : float = 0.035 # 0.035 = 3.5%
		return_resample_freq = "D" # D for daily, W for weekly <-- Sharpe much higher generally if evaluated weekly
		return_calc_methodology = "log" # log or simple