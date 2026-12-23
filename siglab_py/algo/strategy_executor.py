# type: ignore
import sys
import traceback
import os
import io
from contextlib import redirect_stdout
import logging
from dotenv import load_dotenv
import argparse
import re
from datetime import datetime, timedelta, timezone
import time
import arrow
from zoneinfo import ZoneInfo
from typing import List, Dict, Any, Union, Callable
from io import StringIO
import json
import asyncio
from redis import StrictRedis
import pandas as pd
import numpy as np
import inspect
from tabulate import tabulate
from pprint import pformat
import plotext as plt
from importlib.metadata import version as package_version

from requests.exceptions import HTTPError
from ccxt.base.errors import RequestTimeout, ExchangeNotAvailable, NotSupported, NullResponse

from siglab_py.exchanges.any_exchange import AnyExchange
from siglab_py.ordergateway.client import DivisiblePosition, execute_positions

from siglab_py.util.misc_util import get_public_ip
from siglab_py.util.retry_util import retry
from siglab_py.util.datetime_util import parse_trading_window, timestamp_to_active_trading_regions 
from siglab_py.util.simple_math import compute_adjacent_levels, round_to_sigfigs
from siglab_py.util.simple_str import is_int_string, is_float_string, classify_ticker, base_ccy_from_ticker
from siglab_py.util.market_data_util import async_instantiate_exchange, interval_to_ms, get_old_ticker, get_ticker_map
from siglab_py.util.analytic_util import compute_volume_profile
from siglab_py.util.trading_util import calc_eff_trailing_sl
from siglab_py.util.orderbook_util import OrderBookFeatures, extract_ob_features
from siglab_py.util.notification_util import dispatch_notification
from siglab_py.util.aws_util import AwsKmsUtil
from siglab_py.util.module_util import load_module_class
from siglab_py.util.io_util import purge_old_file

from siglab_py.constants import INVALID, JSON_SERIALIZABLE_TYPES, LogLevel, PositionStatus, OrderSide 

current_filename = os.path.basename(__file__)
current_dir : str = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
startup_scripts_dir_path = f"{parent_dir}\\bat"

'''
Error: RuntimeError: aiodns needs a SelectorEventLoop on Windows.
Hack, by far the filthest hack I done in my career: Set SelectorEventLoop on Windows

This is generally fixed by: asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
If not, on call to async_instantiate_exchange, set pass_aiohttp_session to True
'''
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

'''
Usage:
    Step 1. Start candles_providers
        set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
        python candles_provider.py --provider_id aaa --publish_key_prefix macd15m --publish_key_symbol base_ccy --candle_size 1h --how_many_candles 48 --redis_ttl_ms 3600000
        python candles_provider.py --provider_id bbb --publish_key_prefix macd15m --publish_key_symbol base_ccy --candle_size 15m --how_many_candles 96 --redis_ttl_ms 3600000

        Note,
        a. 'ticker_change_map.json' is for ticker change handling.
        b. retart on ticker change?
            candles_provider NO
            gateway.py NO (If will load_market before process each request)
            orderbooks_provider YES (resubscribe on new ticker)

        c. how_many_candles should be larger than compute_candles_stats.sliding_window_how_many_candles by a few times.
            48 = 2 days worth of hourly bars
            96 = 4x24 = 24 hours of 15m bars
            From performance perspective, you don't want to fetch too many candles: You'd pay a performance penalty: That penalty is down chain in candles_ta_provider (compute_candles_stats) instances as candles_provider implement caching strategy: First fetch it fetches full history requested. Subsequent fetches only fetch trailing candles, which is layered on top of historical candles which remains in cache until process is restarted.
        
        d. --publish_key_prefix macd15m --publish_key_symbol base_ccy
            candles_provider will publish candles to redis under topic:
                'candles_publish_topic' : 'candles-$PREFIX$-$SYMBOL$-$EXCHANGE_NAME$-$INTERVAL$'
            
            publish_key_prefix corresponds to $PREFIX$
            --publish_key_symbol can be [denormalized_ticker, or base_ccy]

                "denormalized_ticker" refers to Exchange specific ticker. For example, "ETH/USDT:USDT" is "normalized ticker" for ETH perpetual by CCXT convention. 
                "base_ccy" for this example is "ETH".
                
                Corresponding "denormalized symbols" are what? 
                    For OKX: "ETH-USDT-SWAP"
                    For Hyperliquid: "1" 

                How do you find out?
                >>> import ccxt
                >>> exchange = ccxt.okx()
                >>> markets = exchange.load_markets()
                >>> markets['ETH/USDT:USDT']
                {'id': 'ETH-USDT-SWAP', 'lowercaseId': None, 'symbol': 'ETH/USDT:USDT', 'base': 'ETH', 'quote': 'USDT', 'settle': 'USDT', 'baseId': 'ETH', 'quoteId': 'USDT', 'settleId': 'USDT', 'type': 'swap', 'spot': False, 'margin': False, 'swap': True, 'future': False, 'option': False, ...  'instIdCode': 10461}
                >>> exchange = ccxt.hyperliquid()
                >>> markets = exchange.load_markets()
                >>> markets['ETH/USDC:USDC']
                {'id': '1', 'lowercaseId': None, 'symbol': 'ETH/USDC:USDC', 'base': 'ETH', 'quote': 'USDC', 'settle': 'USDC', 'baseId': '1', 'quoteId': 'USDC', 'settleId': 'USDC', 'type': 'swap', 'spot': False, 'margin': None, 'swap': True, 'future': False, 'option': False, 'index': None, 'active': True, 'contract': True, 'linear': True, 'inverse': False, 'subType': 'linear', ... 'baseName': 'ETH'}

    Step 2. Start candles_ta_providers
        set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
        python candles_ta_provider.py --tickers ETH --candle_size 1h --ma_long_intervals 48 --ma_short_intervals 12 --boillenger_std_multiples 2 --redis_ttl_ms 3600000 --processed_hash_queue_max_size 999 --pypy_compat N
        python candles_ta_provider.py --tickers ETH --candle_size 15m --ma_long_intervals 150 --ma_short_intervals 75 --boillenger_std_multiples 2 --redis_ttl_ms 3600000 --processed_hash_queue_max_size 999 --pypy_compat N

        Note, 
        a. for 15m bars, a sliding window of size 150 means 150 x 15m = 2250 minutes
        b. sliding window sizes are defined by 'candles_ta_provider', not 'candles_provider'!!!
        c. TA like ADX, MACD are sensitive to the number of rows you feed into compute_candles_stats. If in backtests you're feeding months worth of 15m bars and in live trading you're feeding only 24h worth of 15m bars, you may find discrepancies on TAs (live vs backtest).
           Fix is, 
            * candles_provider to fetch longer history: --change how_many_candles from 96 to ~1440 for example (from 24h worth of 15m bar, to 15 days)
            * specify for candles_ta_provider: 
                --tail 96 
              to trim down the candles to much smaller size, so strategy_executor hot loops won't be impacted.
        d. --tickers
            Assuming you have multiple instances of candles_provider running concurrently, and you want current instance to focus on just ETH pairs?
            --tickers ETH-USDT-SWAP (if candles_provider running against OKX, and --publish_key_symbol denormalized_ticker)
            --tickers ETH (if candles_provider --publish_key_symbol base_ccy)
            So here candles_ta_provider setting need match candles_provider publishing settings.

    Step 3. Start orderbooks_provider
        set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
        python orderbooks_provider.py --provider_id ccc --instance_capacity 25 --ts_delta_observation_ms_threshold 150 --ts_delta_consecutive_ms_threshold 150 --redis_ttl_ms 3600000

    Step 4. To trigger candles_providers and orderbooks_provider
        set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
        python trigger_provider.py --provider_id aaa --tickers "okx_linear|SOL/USDT:USDT"
        python trigger_provider.py --provider_id bbb --tickers "okx_linear|SOL/USDT:USDT"
        python trigger_provider.py --provider_id ccc --tickers "okx_linear|SOL/USDT:USDT"

    Step 5. Start strategy_executor
        set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
        python strategy_executor.py --target_strategy_name YourStrategyClassName --gateway_id hyperliquid_01 --default_type linear --rate_limit_ms 100 --encrypt_decrypt_with_aws_kms Y --aws_kms_key_id xxx --apikey xxx --secret xxx --ticker SUSHI/USDC:USDC --order_type limit --amount_base_ccy 45 --residual_pos_usdt_threshold 10 --slices 3 --fees_ccy USDT --wait_fill_threshold_ms 15000 --leg_room_bps 5 --tp_min_percent 1.5 --tp_max_percent 2.5 --sl_percent_trailing 50 --sl_hard_percent 1 --reversal_num_intervals 3 --notification_info_url https://hooks.slack.com/services/xxx --notification_critical_url https://hooks.slack.com/services/xxx --notification_alert_url https://hooks.slack.com/services/xxx --economic_calendar_source xxx --block_entry_impacting_events Y --num_intervals_current_ecoevents 96 --hi_candles_provider_topic mds_assign_aaa --lo_candles_provider_topic mds_assign_bbb --orderbooks_provider_topic mds_assign_ccc --hi_candles_w_ta_topic candles_ta-SOL-USDT-SWAP-hyperliquid-1h-L30-15 --lo_candles_w_ta_topic candles_ta-SOL-USDT-SWAP-hyperliquid-15m-L24-S12 --orderbook_topic orderbooks_SOL/USDT:USDT_hyperliquid --trading_window_start Mon_00:00 --trading_window_end Fri_17:00

        '--target_strategy_name' is your strategy file, containing the lambdas controlling entry, TP/SL logic. Reflection isn't best friend to fastest execution, it is however design intent to allow maximum, maintainable, back-test to live correspondence.
        Bear in mind numba don't support reflection.

        --hi_candles_provider_topic mds_assign_aaa --lo_candles_provider_topic mds_assign_bbb: 
            These are referencing candles_provider provider_id 'aaa'  and 'bbb' (remove 'mds_assign' prefix) from STEP 1.
        --orderbooks_provider_topic mds_assign_ccc: Same, you're referencing provider_id 'ccc' from STEP 3. 

        If your candles_provider fetching 'BTC/USDT:USDT' candles from binance, and your strategy_executor trading 'BTC/USDC:USDC' via lighter DEX, specify:
            --ticker            BTC/USDC:USDC
            --provider_ticker   BTC/USDT:USDT
            --gateway           lighter_01  --> i.e. gateway 'lighter' (remove '01' postfix)
            --provider_exchange binance (not 'Binance', not 'binance_linear')
        Leave --provider_ticker and --provider_exchange null (simply omit from command line) if providers and strategy_executor operate against same exchange.

        Any complex json that's not easy to feed thru command line args?
            Example 1, exchange specific custom params you'd need to pass to create_order.
                For long: --non_unified_params_long 
                        { "tdMode" : "cash" }
                For shorts, non_unified_params_1_short 

            Example 2, Lighter DEX exchange instantiation specification.
                        {
                            "exchange_specific_options" :  {
                                "apiKeyIndex": 0,
                                "accountIndex": 123456,
                                "libraryPath": "C:/lighter/lighter-signer-windows-amd64.dll"
                        }

            Example 3, In additional to 'trading_window_start' and 'trading_window_end', you can define permissible trading hours in UTC in algo_param['params_config']['utc_entry_hours'].

            Very often traders love to trade only US open, sometimes mid week only when weekly trend is more settled:
                {
                    "utc_entry_hours" :  {
                        "0" : [],
                        "1" : [18,19,20,21,22,23],
                        "2" : [18,19,20,21,22,23],
                        "3" : [18,19,20,21,22,23],
                        "4" : [],
                        "5" : [],
                        "6" : []
                    }
                }

            Define complex JSON config in '--params_config_file'.

        What's "L" and "S" means in --hi_candles_w_ta_topic --lo_candles_w_ta_topic?
        L24: long intervals 24
        S12: short intervals 12

        --notification_info_url/notification_critical_url/notification_alert_url: If configured strategy_executor will dispatch notifications to Discord
        --privacy_first: Y (default) or N. If set to Y, Discord notification will mask dollar amounts, only bps and percentages will be included in notifications. 

        Performance and slippages: 
            How tight your loops are will impact whether, for example, if strategy_executor is taking profit before the market start turning against your open position, if you manage to keep as much floating pnl possible when you have the chance. 
            Impact will become increasingly significant as you trade lower timeframe, faster trades. 
            Search log for "loop_duration_sec_history". You will find histogram which logs loops duration every hundred iterations. 
            Things which may impact CPU loading? 
            - 'how_many_candles' (Step 1) your strategy_executor is loading? Are you loading more candles than your strategy actually needs?
            - how many concurrent strategy_executor, candles_ta_providers instances running on the VM?

                2026-02-23 13:46:22,185 [loop_duration_sec_history]
                2026-02-23 13:46:22,185                        Loop Duration (sec) Histogram                  
                    ┌────────────────────────────────────────────────────────────────┐
                62.0┤████                                                            │
                    │████                                                            │
                51.7┤████                                                            │
                    │████                                                            │
                41.3┤████                                                            │
                    │████                                                            │
                31.0┤████                                                            │
                    │████                                                            │
                20.7┤████                                                            │
                    │███████                                                         │
                10.3┤███████   ███                                                   │
                    │█████████████      ███████               ████                   │
                 0.0┤████████████████   ██████████      █████████████            ████│
                    └┬───────────────┬───────────────┬──────────────┬───────────────┬┘
                    0.2             3.2             6.2            9.2           12.2 
                Frequency                     Duration (sec)                           

    Step 6. Start order gateway
        Top of the script for instructions
        https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py

    strategy_executor logs trades in orderhist cache (csv).

    For post trade analysis, use orderhist_cache_viewer.ipynb https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/orderhist_cache_viewer.ipynb 

    If you are running multiple strategy_executor instances, use strategy_master as your strategies dashboard (Just tail the log file), strategies snapshots listed there in tabular format. Key fields displayed:
        * "gateway_id", "ticker", "pos_side", "pos_status", "block_entries", "pnl_live_bps", "max_unreal_live_bps", "sl_trailing_min_threshold_crossed",  "pos_created", "pos_closed", "pos_tp_min_crossed", 
        * "mid", "entry_px", "tp_min_target", "tp_max_target", "sl_price", ...
        * "block_entry_reason", "gateway_hb"
    It'd also dispatch notifications upon changes in strategies statuses.

Debug from VSCode, launch.json:
    {
        "version": "0.2.0",
        "configurations": [
            {
                "name": "Python Debugger: Current File",
                "type": "debugpy",
                "request": "launch",
                "program": "${file}",
                "console": "integratedTerminal",
                "args" : [
                        "--env" , "dev",
                        "--target_strategy_name", "YourStrategyClassName",

                        "--params_config_file", "test_params_for_debug.json",

                        "--gateway_id", "hyperliquid_01",
                        "--default_type", "linear",
                        "--rate_limit_ms", "100",
                        "--encrypt_decrypt_with_aws_kms", "Y",
                        "--aws_kms_key_id", "xxx",
                        "--apikey", "xxx",
                        "--secret", "xxx",

                        "--ticker", "SOL/USDC:USDC",
                        "--order_type", "limit",
                        "--amount_base_ccy", "3",
                        "--slices", "3",
                        "--fees_ccy", "USDT",
                        "--wait_fill_threshold_ms", "15000",
                        "--leg_room_bps", "5",
                        "--tp_min_percent", "3",
                        "--tp_max_percent", "5",
                        "--sl_percent_trailing", "35",
                        "--sl_hard_percent", "2.5",
                        "--reversal_num_intervals", "3",

                        "--economic_calendar_source", "xxx",
                        "--block_entry_impacting_events","Y",
                        "--num_intervals_current_ecoevents", "96",

                        "hi_candles_provider_topic", "mds_assign_aaa",
                        "lo_candles_provider_topic", "mds_assign_bbb",
                        "orderbooks_provider_topic", "mds_assign_ccc",
                        "hi_candles_w_ta_topic", "candles_ta-SOL-USDT-SWAP-hyperliquid-1h-L24-S12",
                        "lo_candles_w_ta_topic", "candles_ta-SOL-USDT-SWAP-hyperliquid-15m-L24-S12",
                        "orderbook_topic", "orderbooks_SOL/USDT:USDT_hyperliquid",

                        "--trading_window_start", "Mon_00:00",
                        "--trading_window_end", "Fri_17:00",

                        "--notification_info_url", "https://hooks.slack.com/services/xxx",
                        "--notification_critical_url", "https://hooks.slack.com/services/xxx",
                        "--notification_alert_url", "https://hooks.slack.com/services/xxx",
                    ],
                "env": {
                    "PYTHONPATH": "${workspaceFolder}"
                }
            }
        ]
    }

    Put complex JSON config in --params_config_file "\siglab\siglab_py\bat\dev\test_params_for_debug.json". Example, Lighter DEX requires additional param for instantiation:
        {
            "exchange_specific_options" :  {
                "apiKeyIndex" : 0,
                "accountIndex": 12345678,
                "libraryPath": "C:\\lighter\\lighter-signer-windows-amd64.dll"
            }
        }

    Important tags in notifications and logs to watch:
        1. #posbreak
        2. #entry/#exit in notifications and ENTRY/EXIT in log
        3. #tpmincross
        4. #block/#unblock/#terminate are commands overrides
        5. #ordernotfound potential position break (See gateway.py)
        6. #target_adj Target adjustment? tp_min_percent/tp_max_percent/sl_hard_percent
        7. #closed_candle_mutation: closed candles supposed to be immutable. But in reality, they aren't: For example late trade processed by exchanges.
        8. #lo_candles_interval_rolled: This marks when strategy_executor gets fresh candles upon candle rolls. For example if you're trading 1h bars, you may find #lo_candles_interval_rolled at 00:00:00:30, 00:00:01:30 ... etc (i.e. 30 seconds after candles rolls) depending on your candles_provider configuration: It's sensitive to --how_many_candles as explained above.

    On every executed ENTRY and EXIT, strategy_executor also snaps two things to redis:
        a. orderbook
            redis key format: orderbooks:entry|exit:{symbol}:{exchange_name}:{ob['timestamp']}
            Example: orderbooks:exit:BTC:binance:1720000000000

        b. candles_w_ta (hi and lo timeframe)
            redis key format: candles:entry|exit:{symbol}:{exchange_name}:{int(dt_now.timestamp() * 1000)}:hi|lo
            Example:
                candles:entry:BTC:binance:1720000000000:hi
                candles:entry:BTC:binance:1720000000000:lo

    Note,
        a. Timestamps are in ms. Orderbook key uses the orderbook's own timestamp, candles key uses the loop's 'dt_now'.
        b. hi_candles_w_ta and lo_candles_w_ta are snapped to separate keys, hence the ':hi' and ':lo' suffixes.
        c. '{symbol}' is the base ccy for crypto tickers, i.e. 'BTC/USDT:USDT' --> 'BTC' (see base_ccy_from_ticker).
           TradFi/unknown tickers, where base_ccy_from_ticker returns None, are used verbatim, e.g. 'HK.00700'.
        d. TTLs: param['mds']['redis']['ob_ttl_ms'] and param['mds']['redis']['candles_ttl_ms'], both 5 years by default.
           Nothing purges these keys in the meantime, so mind redis memory if your algo is chatty.
        e. Candles are serialized the same way candles_ta_provider publishes them, i.e. json.dumps(pd_candles_w_ta.to_json(orient='records')).
           To read back:
                raw = redis_client.get(candles_key) # keys: redis_client.keys(pattern='candles:entry:*')
                pd_candles_w_ta = pd.read_json(StringIO(json.loads(raw.decode('utf-8'))))
        f. '--dump_candles Y' additionally dumps candles to CSV files on disk, see the hot loop.

    See dump_candles_to_redis() for implementation.
'''
param : Dict = {
    'max_position_break_diff_bps' : 3, # max allowable position break threshold in bps, default: 3 bps. If diff between position cache vs exchange exceeds this, strategy_executor will dispatch alert and stop algo. Idea is: Let it run if break is just rounding differences.

    'trailing_stop_mode': "linear", # linear or parabolic
    'non_linear_pow' : 5, # For non-linear trailing stops tightening. 
    'level_granularity' : 0,

    'rolldate_tz' : 'Asia/Hong_Kong', # Roll date based on what timezone?

    'ob_max_age_sec' : 3, # orderbook fetched from message bus: age if exceed 'ob_max_age_sec', algo should fetch ob again itself, discard whatever from message bus.

    'rounding_precision' : 1e8, # Use here is round candles fields timestamp/O/H/L/C/V before converting them to row hashcode. 

    'start_timestamp_ms' : None, # You want your algo to start only after what time?

    # economic_calendar related
    'mapped_regions' : [ 'united_states' ],

    'mapped_event_codes' : [ 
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
        'gdp_growth_rate_yoy',

        'manual_event'
    ],
    'max_current_economic_calendar_age_sec' : 10,
    'num_intervals_current_ecoevents' : 4* 24, # x4 because lo_interval "15m" per 'lo_candles_w_ta_topic': If you want to convert to 24 hrs ...

    'provider_ticker' : None,
    'provider_exchange' : None,

    # Ticker change
    'ticker_change_map' : 'ticker_change_map.json',

    "loop_freq_ms" : 1000, # reduce this if you need trade faster

    'current_filename' : current_filename,
    'current_dir' : parent_dir,
    'startup_scripts_dir_path' : None,

    'max_num_connectivity_errors' : 50,
    'max_num_unique_error_per_sec' : 0.01,

    'housekeep_filename_regex_list' : [ 
        "lo_candles_entry_.*\.csv",
        "hi_candles_entry_.*\.csv"
    ],
    'housekeep_max_age_sec' : 60*60*24,

    'notification' : {
        'footer' : None,

        # notification webhook url's for notifications
        'notification' : {
            'info' : { 'webhook_url' : None },
            'critical' : { 'webhook_url' : None },
            'alert' : { 'webhook_url' : None },
        }
    },

    'mds' : {
        'topics' : {
            "hi_candles_provider_topic" : None,
            "lo_candles_provider_topic" : None,
            "orderbooks_provider_topic" : None,
            "hi_candles_w_ta_topic" : None,
            "lo_candles_w_ta_topic" : None,
            "orderbook_topic" : None,
            "position_topic" : None,
            
            "full_economic_calendars_topic" : "economic_calendars_full_$SOURCE$",

            'command': 'tg_command'
        },
        'redis' : {
            'host' : 'localhost',
            'port' : 6379,
            'db' : 0,
            'ttl_ms' : 1000*60*15, # 15 min
            'ob_ttl_ms' : 1000*60*60*24 *365 *5, # 5 years
            'candles_ttl_ms' : 1000*60*60*24 *365 *5, # 5 years
            'position_summary_ttl_ms' : 1000*30 # 30 sec
        }
    }
}

logging.Formatter.converter = time.gmtime
logger = logging.getLogger()
log_level = logging.INFO # DEBUG --> INFO --> WARNING --> ERROR
logger.setLevel(log_level)
format_str = '%(asctime)s %(message)s'
formatter = logging.Formatter(format_str)
sh = logging.StreamHandler()
sh.setLevel(log_level)
sh.setFormatter(formatter)
logger.addHandler(sh)

POSITION_CACHE_COLUMNS = [ 
            'exchange', 'ticker',
            'status', 
            'pos', 'pos_usdt', # pos and pos_usdt: For longs, it's positive number. For shorts, it's a negative number. 
            'multiplier', 'created', 'trade_age_num_intervals', 'tp_min_crossed', 'closed', 
            'pos_entries',
             
            'tp_min_percent',
            'tp_max_percent',
            'sl_hard_percent',
            'sl_adj_percent',

            'entry_px', 
            'tp_max_target',
			'tp_min_target',
            'sl_price',
            'max_pnl_potential_bps',
            'close_px',

            'ob_mid', 
            'spread_bps', # This is spread between bests 
            'spread_bps_by_order_notional', # This is spread, by order notional you're trading. If you hit the market in one slice, that's the spread you will be paying.
            'spread_bps_by_order_100k_notional', # Spread for first 100k
            'ob_best_bid', 'ob_best_ask', 'level_granularity', 'level_below', 'level_above',

            'unreal_live',
            'max_unreal_live',
            'max_pain',
            'max_recovered_pnl',
            'pnl_live_bps',
            'pnl_open_bps',
            'max_unreal_live_bps',
            'max_unreal_open_bps',
			
            'running_sl_percent_hard',
            'sl_trailing_min_threshold_crossed',
            'sl_percent_trailing',
            'effective_tp_trailing_percent',
            'loss_trailing'
        ]


ORDERHIST_CACHE_COLUMNS = [  'datetime', 'timestamp_ms', 'exchange', 'ticker', 'reason', 'reason2', 'side', 'avg_price', 'amount', 'pnl', 'pnl_bps', 'max_unreal_live_bps', 'max_pain', 'fees', 'slippage_bps', 'remarks' ]
BASIC_CANDLES_COLUMNS = ['timestamp_ms', 'open', 'high', 'low', 'close', 'volume']

closed_hi_candles_cache = {}
closed_lo_candles_cache = {}

def log(message : str, log_level : LogLevel = LogLevel.INFO):
    if log_level.value<LogLevel.WARNING.value:
        logger.info(message)

    elif log_level.value==LogLevel.WARNING.value:
        logger.warning(message)

    elif log_level.value==LogLevel.ERROR.value:
        logger.error(message)

def parse_args():
    parser = argparse.ArgumentParser() 

    parser.add_argument("--env", help="Environment: dev, prod (default).", default='prod')
    parser.add_argument("--startup_scripts_dir_path", help="where you put your bat/sh startup files? Default: startup_scripts_dir_path={parent_dir}\\bat", default=startup_scripts_dir_path)
    parser.add_argument("--params_config_file", help="Put more complex config here (One's thats not easy to feed thru command line args). Default: None", default=None)

    parser.add_argument(
        '--target_strategy_name',
        type=str,
        default=None,
        help='Name of strategy class to be imported as TargetStrategy. If not specified, StrategyBase (dummy strategy which wont fire any order) will be loaded.'
    )

    parser.add_argument("--gateway_id", help="gateway_id: Where are you sending your order?", default=None)

    parser.add_argument("--default_type", help="default_type: spot, linear, inverse, futures ...etc", default='linear')
    parser.add_argument("--rate_limit_ms", help="rate_limit_ms: Check your exchange rules", default=100)

    parser.add_argument("--trading_window_start", help="Start of trading window. Set as blank if trading not confined to particular trading window. Format: Fri_00:00", default='')
    parser.add_argument("--trading_window_end", help="End of trading window.", default='')

    parser.add_argument("--encrypt_decrypt_with_aws_kms", help="Y or N. If encrypt_decrypt_with_aws_kms=N, pass in apikey, secret and passphrase unencrypted (Not recommended, for testing only). If Y, they will be decrypted using AMS KMS key.", default='N')
    parser.add_argument("--aws_kms_key_id", help="AWS KMS key ID", default=None)
    parser.add_argument("--apikey", help="Exchange apikey", default=None)
    parser.add_argument("--secret", help="Exchange secret", default=None)
    parser.add_argument("--passphrase", help="Exchange passphrase", default=None)
    parser.add_argument("--verbose", help="logging verbosity, Y or N (default).", default='N')

    parser.add_argument("--ticker", help="Ticker you're trading. Example BTC/USDC:USDC", default=None)
    parser.add_argument("--long_short", help="long_short (Default, can trade both sides), long_only, short_only", default='long_short')
    parser.add_argument("--directional_override", help="Directional bias override, permissible values: long, short, both, None (Default: No override). Override means: strategies can use 'directional_override' to override Trend Bias (or 'Northstar') logic, if any, in lambdas. 'both' means long OR SHORT.", default=None)
    parser.add_argument("--order_type", help="Order type: market or limit", default=None)
    parser.add_argument("--amount_quote_ccy", help="Order amount in quote ccy (USD, USDT or USDC ...etc). Always positive, even for sell trades.", default=None)
    parser.add_argument("--amount_base_ccy", help="Order amount in base ccy (Not # contracts). Always positive, even for sell trades.", default=None)
    parser.add_argument("--max_pos_amount_quote_ccy", help="Allows for sliced entries. Default is set to 'amount_quote_ccy'", default=None)
    parser.add_argument("--max_pos_amount_base_ccy", help="Allows for sliced entries. Default is set to 'amount_base_ccy'", default=None)
    parser.add_argument("--residual_pos_usdt_threshold", help="If pos_usdt<=residual_pos_usdt_threshold (in USD, default $100), PositionStatus will be marked to CLOSED. Used in combination with max_position_break_diff_bps", default=100)
    parser.add_argument("--max_position_break_diff_bps", help="max allowable position break threshold in bps, default: 3 bps. Used in combination with residual_pos_usdt_threshold. If diff between position cache vs exchange exceeds this, strategy_executor will dispatch alert and stop algo. Idea is: Let it run if break is just rounding differences.", default=3)
    parser.add_argument("--leg_room_bps", help="Leg room, for Limit orders only. A more positive leg room is a more aggressive order to get filled. i.e. Buy at higher price, Sell at lower price.", default=5)
    parser.add_argument("--slices", help="Algo can break down larger order into smaller slices. Default: 1", default=1)
    parser.add_argument("--exit_slices", help="# slices for exits. Why separate config for exit? Very often, for exits you want get done quicker. Default: max(1, slices/2) where 'slices' refers to # slices for entries.", default=None)
    parser.add_argument("--fees_ccy", help="If you're trading crypto, CEX fees USDT, DEX fees USDC in many cases. Default None, in which case gateway won't aggregatge fees from executions for you.", default=None)
    parser.add_argument("--wait_fill_threshold_ms", help="Limit orders will be cancelled if not filled within this time. Remainder will be sent off as market order.", default=15000)
    parser.add_argument("--exit_wait_fill_threshold_ms", help="exit_wait_fill_threshold_ms is for exits. We have a separate settings because generally for entries you have more time to wait around than exits. If not specified, default is 1000 ms.", default=1000)
    parser.add_argument("--max_slippage_percent_tp_min", help="max_slippage_percent_tp_min is for max slippage control at the point when order is dispatched to gateway and gateway executing the first slice. It's enforced on gateway side. This is for ENTRIES only. For EXITS, generally you just want to get out. 20% max_slippage_percent_tp_min means 20% on tp_min_percent. If tp_min_percent is 1%, then max tolerance is 1% x 20% = 0.2% slippage from ref_price (i.e. mid at the time when orders dispatched to gateway). Default: None (i.e. Not enforced).", default=None)
    
    parser.add_argument("--tp_min_percent", help="For trailing stops. Min TP in percent, i.e. No TP until pnl at least this much.", default=None)
    parser.add_argument("--tp_max_percent", help="For trailing stops. Max TP in percent, i.e. Price target", default=None)
    parser.add_argument("--sl_percent_trailing", help="For trailing stops. trailing SL in percent, please refer to trading_util.calc_eff_trailing_sl for documentation.", default=None)
    parser.add_argument("--default_effective_tp_trailing_percent", help="Default for sl_percent_trailing when pnl still below tp_min_percent. Default: float('inf'), meaing trailing stop mechanism will not be activated.", default=float('inf'))
    parser.add_argument("--min_effective_tp_trailing_percent", help="Don't tighten trailing stops to zero after we get to tp_max_percent: Leave a little breathing room to let the trade fly? Default: 1% (1% of 100bps pnl is to give back max 1 bps)", default=1)
    parser.add_argument("--sl_adj_percent", help="Increment used in SL adj in percent.", default=0)
    parser.add_argument("--sl_hard_percent", help="Hard stop in percent.", default=2)
    parser.add_argument("--sl_num_intervals_delay", help="Number of intervals to wait before re-entry allowed after SL. Default 1", default=1)
    parser.add_argument("--reversal_num_intervals", help="How many reversal candles to confirm reversal?", default=3)
    parser.add_argument("--max_trade_age_num_intervals", help="Max position age in # lo intervals, default None (i.e. Not enforced). If exceeded, position will be closed whether pnl still light green, or red.", default=None)

    parser.add_argument("--trailing_stop_mode", help="This is for trailing stops tightening 'calc_eff_trailing_sl': linear or parabolic. Default: linear", default='linear')
    parser.add_argument("--non_linear_pow", help="For non-linear trailing stops tightening, have a look at call to 'calc_eff_trailing_sl'. Default: 5", default=5)
    parser.add_argument("--recover_min_percent", help="This is minimum unreal pnl recovery when your trade is red before trailing stop mechanism will be activated: max_recovered_pnl_percent_notional>=recover_min_percent and abs(max_pain_percent_notional)>=recover_max_pain_percent. Default: float('inf'), meaing trailing stop won't be fired.", default=float('inf'))
    parser.add_argument("--recover_max_pain_percent", help="This is minimum max_pain endured when your trade is red. For trailing stop mechanism will be activated: max_recovered_pnl_percent_notional>=recover_min_percent and abs(max_pain_percent_notional)>=recover_max_pain_percent. Default: float('inf'), meaing trailing stop mechanism will remain inactive.", default=float('inf'))
    parser.add_argument("--tp_min_threshold_mode", help="When to trigger calc_eff_trailing_sl? When we say the trade has reached tp_min_percent? open (default), or live. 'open' means evaluation use 'max_unreal_open_bps'. 'live' means evaluation use 'max_unreal_live_bps'", default="open")

    parser.add_argument("--build_volume_profile", help="Compute volume profile? Y or N (default).", default='N')

    parser.add_argument("--one_shot_only", help="If true, after first TP or SL, strategy will exit. Y or N (default).", default='N')
    
    parser.add_argument("--economic_calendar_source", help="Source of economic calendar'. Default: None", default=None)
    parser.add_argument("--num_intervals_current_ecoevents", help="Num intervals to block on incoming/outgoing economic events. For 15m bars for example, num_intervals_current_ecoevents=4*24 means 24 hours. Default: 0", default=0)
    parser.add_argument("--block_entry_impacting_events", help="Block entries if any impacting economic events 'impacting_economic_calendars'. Default N", default='N')
    
    parser.add_argument("--fetch_position_with_retry", help="Y or N (default). fetch_position is for position reconciliation. If set to Y, fetch_position with retries may slow down the algo, but fewer false alerts.", default='N')
    parser.add_argument("--loop_freq_ms", help="Loop delays. Reduce this if you want to trade faster.", default=5000)
    parser.add_argument("--ttl_ms", help="TTL (ms) when publish to redis. Default 15min.", default=1000*60*15)
    parser.add_argument("--position_summary_ttl_ms", help="TTL (ms) when publish to redis. Default 30_000, or 30 sec.", default=1000*30)

    parser.add_argument("--notification_info_url", help="Webhook url for INFO", default=None)
    parser.add_argument("--notification_critical_url", help="Webhook url for CRITICAL", default=None)
    parser.add_argument("--notification_alert_url", help="Webhook url for ALERT", default=None)

    parser.add_argument("--privacy_first", help="Y (default) or N. If set to True, notional, position size and pnl in $ will be excluded from notifications.", default='Y')

    parser.add_argument("--dump_candles", help="Dump candles_w_ta to disk if enabled, this is for trouble shooting purposes. strategy_executor by default dump candles to redis on entries and exits regardless. Y or N (default).", default='N')

    parser.add_argument("--pass_aiohttp_session", help=" Set to True, if you run on Windows, and error after exchange instantiate but first CCXT calls such as load_markets: aiodns.error.DNSError: (11, 'Could not contact DNS servers'). Y or N (default).", default='N')

    parser.add_argument("--start_timestamp_ms", help="You want your algo to start only after what time? This is timestamp in ms. Default is None (start immediately)", default=None)

    parser.add_argument("--hi_candles_provider_topic", help="hi_candles provider redis topic. Example mds_assign_aaa, this is for strategy_executor to trigger provider. No provider triggering if set to None (default).", default=None)
    parser.add_argument("--lo_candles_provider_topic", help="lo_candles provider redis topic. Example mds_assign_bbb, this is for strategy_executor to trigger provider. No provider triggering if set to None (default).", default=None)
    parser.add_argument("--orderbooks_provider_topic", help="orderbooks provider redis topic. Example mds_assign_ccc, this is for strategy_executor to trigger provider. No provider triggering if set to None (default).", default=None)
    parser.add_argument("--hi_candles_w_ta_topic", help="hi_candles TA redis topic. Example candles_ta-SOL-USDT-SWAP-hyperliquid-1h, this is for strategy_executor source candles TA from redis.", default=None)
    parser.add_argument("--lo_candles_w_ta_topic", help="lo_candles TA redis topic. Example candles_ta-SOL-USDT-SWAP-hyperliquid-15m, this is for strategy_executor source candles TA from redis.", default=None)
    parser.add_argument("--orderbook_topic", help="lo_candles TA redis topic. Example orderbooks_SOL/USDT:USDT_hyperliquid, this is for strategy_executor source orderbooks from redis.", default=None)
    parser.add_argument("--provider_ticker", help="Ticker you're trading. Example BTC/USDT:USDT for where you're actually trading. However, if your candles provider is sourcing from different exchange where ticker is different? BTC/USDC:USDC?", default=None)
    parser.add_argument("--provider_exchange", help="Exchange name of candles provider, not exchange you're trading. If you're trading binance (Mostly USDT pairs) and your candles provider is sourcing from lighter DEX (USDC pairs), then you need to configure this.", default=None)

    args, additional_args = parser.parse_known_args()

    param['env'] = args.env
    param['startup_scripts_dir_path'] = args.startup_scripts_dir_path
    param['params_config_file'] = args.params_config_file
    params_config_file : str = f"{param['startup_scripts_dir_path']}\\{param['env']}\\{args.params_config_file}"
    param['params_config'] = None
    param['exchange_specific_options'] = None
    if os.path.exists(params_config_file):
        print(f"Loading params_config from: {params_config_file}")

        with open(params_config_file, 'r', encoding='utf-8') as f:
                param['params_config'] = json.load(f)
                print(f"Loaded params_config from: {params_config_file}")

                if 'exchange_specific_options' in param['params_config']:
                    param['exchange_specific_options'] = param['params_config']['exchange_specific_options']
                    print(f"exchange_specific_options loaded: {param['exchange_specific_options']}")

    param['target_strategy_name'] = args.target_strategy_name

    param['gateway_id'] = args.gateway_id
    param['default_type'] = args.default_type
    param['rate_limit_ms'] = int(args.rate_limit_ms)

    param['trading_window_start'] = args.trading_window_start
    param['trading_window_end'] = args.trading_window_end
    
    if args.encrypt_decrypt_with_aws_kms:
        if args.encrypt_decrypt_with_aws_kms=='Y':
            param['encrypt_decrypt_with_aws_kms'] = True
        else:
            param['encrypt_decrypt_with_aws_kms'] = False
    else:
        param['encrypt_decrypt_with_aws_kms'] = False

    param['aws_kms_key_id'] = args.aws_kms_key_id
    param['apikey'] = args.apikey
    param['secret'] = args.secret
    param['passphrase'] = args.passphrase
    if args.verbose:
        if args.verbose=='Y':
            param['verbose'] = True
        else:
            param['verbose'] = False
    else:
        param['verbose'] = False

    param['ticker'] = args.ticker
    param['long_short'] = args.long_short
    param['directional_override'] = args.directional_override
    param['order_type'] = args.order_type
    param['amount_quote_ccy'] = float(args.amount_quote_ccy) if args.amount_quote_ccy else None
    param['max_pos_amount_quote_ccy'] = param['amount_quote_ccy']
    if param['amount_quote_ccy'] and args.max_pos_amount_quote_ccy:
        param['max_pos_amount_quote_ccy'] = max(
            float(args.max_pos_amount_quote_ccy), 
            param['amount_quote_ccy']
        )
    param['amount_base_ccy'] = float(args.amount_base_ccy) if args.amount_base_ccy else None
    param['max_pos_amount_base_ccy'] = param['amount_base_ccy']
    if param['amount_base_ccy'] and args.max_pos_amount_base_ccy:
        param['max_pos_amount_base_ccy'] = max(
            float(args.max_pos_amount_base_ccy), 
            param['amount_base_ccy']
        )
    param['residual_pos_usdt_threshold'] = float(args.residual_pos_usdt_threshold)
    param['max_position_break_diff_bps'] = float(args.max_position_break_diff_bps)
    param['leg_room_bps'] = int(args.leg_room_bps)
    param['slices'] = int(args.slices)
    param['exit_slices'] = int(args.exit_slices) if args.exit_slices else max(1, int(param['slices']/2)) 
    param['fees_ccy'] = args.fees_ccy
    param['wait_fill_threshold_ms'] = int(args.wait_fill_threshold_ms)
    param['exit_wait_fill_threshold_ms'] = int(args.exit_wait_fill_threshold_ms)
    param['max_trade_age_num_intervals'] = int(args.max_trade_age_num_intervals) if args.max_trade_age_num_intervals else None
    param['max_slippage_percent_tp_min'] = float(args.max_slippage_percent_tp_min) if args.max_slippage_percent_tp_min else None

    param['tp_min_percent'] = float(args.tp_min_percent)
    param['tp_max_percent'] = float(args.tp_max_percent)
    param['sl_percent_trailing'] = float(args.sl_percent_trailing)
    param['default_effective_tp_trailing_percent'] = float(args.default_effective_tp_trailing_percent)
    param['min_effective_tp_trailing_percent'] = float(args.min_effective_tp_trailing_percent)
    param['sl_adj_percent'] = float(args.sl_adj_percent)
    param['sl_hard_percent'] = float(args.sl_hard_percent)
    param['sl_num_intervals_delay'] = int(args.sl_num_intervals_delay)
    param['reversal_num_intervals'] = int(args.reversal_num_intervals)
    param['trailing_stop_mode'] = args.trailing_stop_mode
    param['non_linear_pow'] = float(args.non_linear_pow)
    param['recover_min_percent'] = float(args.recover_min_percent)
    param['recover_max_pain_percent'] = float(args.recover_max_pain_percent)
    param['tp_min_threshold_mode'] = args.tp_min_threshold_mode

    if args.build_volume_profile:
        if args.build_volume_profile=='Y':
            param['build_volume_profile'] = True
        else:
            param['build_volume_profile'] = False
    else:
        param['build_volume_profile'] = False

    if args.one_shot_only:
        if args.one_shot_only=='Y':
            param['one_shot_only'] = True
        else:
            param['one_shot_only'] = False
    else:
        param['one_shot_only'] = False

    param['economic_calendar_source'] = args.economic_calendar_source

    if args.block_entry_impacting_events:
        if args.block_entry_impacting_events=='Y':
            param['block_entry_impacting_events'] = True
        else:
            param['block_entry_impacting_events'] = False
    else:
        param['block_entry_impacting_events'] = False

    param['num_intervals_current_ecoevents'] = int(args.num_intervals_current_ecoevents)
    
    param['mds']['topics']['hi_candles_provider_topic'] = args.hi_candles_provider_topic.strip() if args.hi_candles_provider_topic else None
    param['mds']['topics']['lo_candles_provider_topic'] = args.lo_candles_provider_topic.strip() if args.lo_candles_provider_topic else None
    param['mds']['topics']['orderbooks_provider_topic'] = args.orderbooks_provider_topic.strip() if args.orderbooks_provider_topic else None

    param['mds']['topics']['hi_candles_w_ta_topic'] = args.hi_candles_w_ta_topic.strip() if args.hi_candles_w_ta_topic else None
    param['mds']['topics']['lo_candles_w_ta_topic'] = args.lo_candles_w_ta_topic.strip() if args.lo_candles_w_ta_topic else None
    param['mds']['topics']['orderbook_topic'] = args.orderbook_topic.strip() if args.orderbook_topic else None

    param['provider_ticker'] = args.provider_ticker.strip() if args.provider_ticker else None
    param['provider_exchange'] = args.provider_exchange.strip() if args.provider_exchange else None

    if args.fetch_position_with_retry:
        if args.fetch_position_with_retry=='Y':
            param['fetch_position_with_retry'] = True
        else:
            param['fetch_position_with_retry'] = False
    else:
        param['fetch_position_with_retry'] = False
    param['loop_freq_ms'] = int(args.loop_freq_ms)

    param['mds']['redis']['ttl_ms'] = int(args.ttl_ms)
    param['mds']['redis']['position_summary_ttl_ms'] = int(args.position_summary_ttl_ms)

    param['notification']['notification']['info']['webhook_url'] = args.notification_info_url
    param['notification']['notification']['critical']['webhook_url'] = args.notification_critical_url
    param['notification']['notification']['alert']['webhook_url'] = args.notification_alert_url

    param['notification']['footer'] = f"From {param['current_filename']} {param['gateway_id']}"

    if args.privacy_first:
        if args.privacy_first=='Y':
            param['privacy_first'] = True
        else:
            param['privacy_first'] = False
    else:
        param['privacy_first'] = True

    if args.dump_candles:
        if args.dump_candles=='Y':
            param['dump_candles'] = True
        else:
            param['dump_candles'] = False
    else:
        param['dump_candles'] = False

    if args.pass_aiohttp_session:
        if args.pass_aiohttp_session=='Y':
            param['pass_aiohttp_session'] = True
        else:
            param['pass_aiohttp_session'] = False
    else:
        param['pass_aiohttp_session'] = False

    param['start_timestamp_ms'] = int(args.start_timestamp_ms) if args.start_timestamp_ms else None

    if additional_args:
        for i in range(0, len(additional_args), 2):
            if i + 1 < len(additional_args):
                key = additional_args[i].lstrip('-')
                value = additional_args[i+1]

                if is_int_string(value):
                    value = int(value)
                elif is_float_string(value):
                    value = float(value)
                else:
                    if "," in value:
                        some_list = [ x.strip() for x in value.split(",") ]
                        _some_list = []
                        for x in some_list:
                            if is_int_string(x):
                                _some_list.append(int(x))
                            elif is_float_string(x):
                                _some_list.append(float(x))
                            else:
                                if x.strip().upper() in [ "Y", "N" ]:
                                    _some_list.append(True if x.strip().upper()=="Y" else False)
                                else:
                                    _some_list.append(x.strip())
                        value = _some_list
                    else:
                        if value.strip().upper() in [ "Y", "N" ]:
                            value = True if value.strip().upper()=="Y" else False

                param[key] = value
            else:
                print(f"Unknown lone argument: {additional_args[i]}")

def init_redis_client() -> StrictRedis:
    redis_client : StrictRedis = StrictRedis(
                    host = param['mds']['redis']['host'],
                    port = param['mds']['redis']['port'],
                    db = 0,
                    ssl = False
                )
    try:
        redis_client.keys()
    except ConnectionError as redis_conn_error:
        err_msg = f"Failed to connect to redis: {param['mds']['redis']['host']}, port: {param['mds']['redis']['port']}"
        raise ConnectionError(err_msg)
    
    return redis_client

def dump_candles_to_redis(
    redis_client : StrictRedis,
    pd_hi_candles_w_ta : Union[pd.DataFrame, None],
    pd_lo_candles_w_ta : Union[pd.DataFrame, None],
    ticker : str,
    exchange_name : str,
    timestamp_ms : int,
    entry_or_exit : str,
    ttl_ms : int
):
    ticker_class : str = classify_ticker(ticker)
    base_ccy : Union[str, None] = base_ccy_from_ticker(ticker) # None for tradfi/unknown tickers
    key_symbol : str = base_ccy if base_ccy else ticker

    expiry_sec : int = int(ttl_ms/1000)

    for hi_or_lo, pd_candles_w_ta in [ ('hi', pd_hi_candles_w_ta), ('lo', pd_lo_candles_w_ta) ]:
        candles_key : str = f"candles:{entry_or_exit}:{key_symbol}:{exchange_name}:{timestamp_ms}:{hi_or_lo}"
        try:
            data = pd_candles_w_ta.to_json(orient='records')
            redis_client.set(name=candles_key, value=json.dumps(data).encode('utf-8'), ex=expiry_sec)

            log(f"dumped {entry_or_exit} candles to redis {candles_key} # rows: {pd_candles_w_ta.shape[0]}, {sys.getsizeof(data, -1)} bytes, ex: {expiry_sec} sec. ticker_class: {ticker_class}, base_ccy: {base_ccy}")
        except Exception as dump_candles_exception:
            log(f"dump_candles_to_redis: failed. candles_key: {candles_key}, ticker: {ticker}, exchange_name: {exchange_name}, entry_or_exit: {entry_or_exit}. Error: {dump_candles_exception}", log_level=LogLevel.ERROR)

def fetch_economic_events(redis_client, topic) -> List[Dict]:
    restored = redis_client.get(topic)
    if restored:
        restored = json.loads(restored)
        for economic_calendar in restored:
            '''
            Format: 
                'calendar_id': '1234567'
                'category': 'Building Permits'
                'region': 'united_states'
                'event': 'Building Permits Prel'
                'event_code': 'building_permits_prel'
                'ccy': ''
                'importance': '3'
                'actual': 1.386
                'forecast': 1.45
                'previous': 1.44
                'pos_neg': 'bearish'
                'datetime': datetime.datetime(2024, 6, 20, 20, 30)
                'calendar_item_timestamp_ms': 1718886600000
                'calendar_item_timestamp_sec': 1718886600
                'source': 'xxx'    
            '''
            economic_calendar['datetime'] = arrow.get(economic_calendar['datetime']).datetime
            economic_calendar['datetime'] = economic_calendar['datetime'].replace(tzinfo=None) 
    return restored

async def main():
    version_siglab_py = package_version('siglab_py')
    version_ccxt = package_version('ccxt')
    version_pandas = package_version('pandas')
    version_numpy = package_version('numpy')
    param['versions'] = {
        'siglab_py' : version_siglab_py,
        'ccxt' : version_ccxt,
        'pandas' : version_pandas,
        'numpy' : version_numpy,
    }

    parse_args()

    print(f"target_strategy_name: {param['target_strategy_name']}")
    strategy_cls = load_module_class(param["target_strategy_name"])
    if strategy_cls is None:
        from siglab_py.algo.strategy_base import StrategyBase
        TargetStrategy = StrategyBase
    else:
        TargetStrategy = strategy_cls

    orderhist_cache_file_name = f"$STRATEGY_CLASS_NAME$_orderhist_cache_$GATEWAY_ID$.csv"
    orderhist_cache_file_name = orderhist_cache_file_name.replace("$STRATEGY_CLASS_NAME$", TargetStrategy.__name__)
    position_cache_file_name = f"$STRATEGY_CLASS_NAME$_position_cache_$GATEWAY_ID$.csv"
    position_cache_file_name = position_cache_file_name.replace("$STRATEGY_CLASS_NAME$", TargetStrategy.__name__)

    order_notional_adj_func : Callable[..., Dict[str, float]] = TargetStrategy.order_notional_adj
    allow_entry_initial_func : Callable[..., Dict[str, bool]] = TargetStrategy.allow_entry_initial
    allow_entry_final_func : Callable[..., Dict[str, Union[bool, float, None]]] = TargetStrategy.allow_entry_final
    sl_adj_func : Callable[..., Dict[str, float]] = TargetStrategy.sl_adj
    trailing_stop_threshold_eval_func : Callable[..., Dict[str, float]] = TargetStrategy.trailing_stop_threshold_eval
    tp_eval_func : Callable[..., bool] = TargetStrategy.tp_eval
    
    redis_client : StrictRedis = init_redis_client()

    gateway_id : str = param['gateway_id']

    fh = logging.FileHandler(f"strategy_executor_{param['gateway_id']}_{TargetStrategy.__name__}.log", encoding='utf-8')
    fh.setLevel(log_level)
    fh.setFormatter(formatter)     
    logger.addHandler(fh)

    public_ip : str = get_public_ip()
    log(f"public_ip: {public_ip}")

    '''
    DO NOT LOG 'param' after secrets (apikey, secret, passphrase) decrypted!!!
    Just to be safe, we do this more explicitly below.
    '''
    _param = param.copy()
    del _param['secret']
    del _param['passphrase']
    log(f"Strategy startup parameters: {json.dumps(_param, indent=4)}")
    del _param

    log(f"orderhist_cache_file_name: {orderhist_cache_file_name}")
    log(f"position_cache_file_name: {position_cache_file_name}")
    
    exchange_name : str = gateway_id.split('_')[0] # For example, binance_1 (not 'binance_linear_1', not 'Binance'. This needs to be compatible with your gateway setting and also providers settings.)

    ticker_change_map = None
    with open(param['ticker_change_map'], 'r', encoding='utf-8') as f:
        ticker_change_map : List[Dict[str, Union[str, int]]] = json.load(f)
        log(f"ticker_change_map loaded from {param['ticker_change_map']}")
        log(json.dumps(ticker_change_map))

    ticker : str = param['ticker']
    provider_ticker : str = param['provider_ticker']
    _provider_ticker : str = provider_ticker
    provider_exchange : str = param['provider_exchange']
    provider_exchange = provider_exchange if provider_exchange else exchange_name

    _ticker = ticker # In case ticker changes ...
    if ticker_change_map:
        old_ticker = get_old_ticker(_ticker, ticker_change_map)
        if old_ticker:
            ticker_change_mapping = get_ticker_map(old_ticker, ticker_change_map)
            ticker_change_cutoff_sec = int(ticker_change_mapping['cutoff_ms']) / 1000
            if datetime.now().timestamp()<ticker_change_cutoff_sec:
                _ticker = old_ticker

        if provider_ticker:
            old_ticker = get_old_ticker(provider_ticker, ticker_change_map)
            if old_ticker:
                ticker_change_mapping = get_ticker_map(old_ticker, ticker_change_map)
                ticker_change_cutoff_sec = int(ticker_change_mapping['cutoff_ms']) / 1000
                if datetime.now().timestamp()<ticker_change_cutoff_sec:
                    _provider_ticker = old_ticker
        else:
            _provider_ticker = _ticker

    ordergateway_pending_orders_topic : str = 'ordergateway_pending_orders_$GATEWAY_ID$'
    ordergateway_pending_orders_topic = ordergateway_pending_orders_topic.replace("$GATEWAY_ID$", gateway_id)
    
    ordergateway_executions_topic : str = "ordergateway_executions_$GATEWAY_ID$"
    ordergateway_executions_topic = ordergateway_executions_topic.replace("$GATEWAY_ID$", gateway_id)

    position_topic : str = "position_$STRATEGY_CLASS_NAME$_$GATEWAY_ID$_$TICKER$"
    position_topic = position_topic.replace("$GATEWAY_ID$", gateway_id)
    position_topic = position_topic.replace("$TICKER$", _ticker.replace("/","_").replace(":","_"))
    position_topic = position_topic.replace("$STRATEGY_CLASS_NAME$", param["target_strategy_name"])

    hi_candles_w_ta_topic : str = param['mds']['topics']['hi_candles_w_ta_topic']
    lo_candles_w_ta_topic : str = param['mds']['topics']['lo_candles_w_ta_topic']
    orderbook_topic : str = param['mds']['topics']['orderbook_topic']

    command_topic : str = param['mds']['topics']['command']

    hi_candles_provider_topic : str = param['mds']['topics']['hi_candles_provider_topic']
    lo_candles_provider_topic : str = param['mds']['topics']['lo_candles_provider_topic']
    orderbooks_provider_topic : str = param['mds']['topics']['orderbooks_provider_topic']
    
    # economic_calendar_source
    full_economic_calendars_topic : str = param['mds']['topics']['full_economic_calendars_topic']
    full_economic_calendars_topic  = full_economic_calendars_topic.replace('$SOURCE$', param['economic_calendar_source']) if param['economic_calendar_source'] else None

    log(f"hi_candles_w_ta_topic: {hi_candles_w_ta_topic}")
    log(f"lo_candles_w_ta_topic: {lo_candles_w_ta_topic}")
    log(f"hi_candles_provider_topic: {hi_candles_provider_topic}")
    log(f"lo_candles_provider_topic: {lo_candles_provider_topic}")
    log(f"provider_ticker: {_provider_ticker}")
    log(f"provider_exchange: {provider_exchange}")
    log(f"orderbook_topic: {orderbook_topic}")
    log(f"ordergateway_pending_orders_topic: {ordergateway_pending_orders_topic}")
    log(f"ordergateway_executions_topic: {ordergateway_executions_topic}")
    log(f"position_topic: {position_topic}")
    log(f"full_economic_calendars_topic: {full_economic_calendars_topic}")
    log(f"command_topic: {command_topic}")

    algo_param = param # aliases

    strategic_specific_algo_param = TargetStrategy.get_strategy_algo_params()
    for entry in strategic_specific_algo_param:
        algo_param[entry['key']] = entry['val']

    hi_candle_size : str = hi_candles_w_ta_topic.split('-')[-3]
    lo_candle_size : str = lo_candles_w_ta_topic.split('-')[-3]
    hi_interval = hi_candle_size[-1]
    hi_num_intervals : int = int(hi_candle_size.replace(hi_interval,''))
    hi_interval_ms : int = interval_to_ms(hi_interval) * hi_num_intervals
    lo_interval = lo_candle_size[-1]
    lo_num_intervals : int = int(lo_candle_size.replace(lo_interval,''))
    lo_interval_ms : int = interval_to_ms(lo_interval) * lo_num_intervals

    min_sl_age_ms : int = lo_interval_ms * param['sl_num_intervals_delay']
    num_intervals_current_ecoevents_ms : int = lo_interval_ms * param['num_intervals_current_ecoevents']

    log(f"hi_candle_size: {hi_candle_size}, hi_interval_ms: {hi_interval_ms:,}")
    log(f"lo_candle_size: {lo_candle_size}, lo_interval_ms: {lo_interval_ms:,}")
    log(f"num_intervals_current_ecoevents: {param['num_intervals_current_ecoevents']}, num_intervals_current_ecoevents_ms: {num_intervals_current_ecoevents_ms:,} (~{num_intervals_current_ecoevents_ms/1000/60/60} hrs)")
    
    strategy_indicators = TargetStrategy.get_strategy_indicators()
    position_cache_columns = POSITION_CACHE_COLUMNS + strategy_indicators
    pd_position_cache = pd.DataFrame(columns=position_cache_columns)

    orderhist_cache = pd.DataFrame(columns=ORDERHIST_CACHE_COLUMNS)

    notification_params : Dict[str, Any] = param['notification']

    if not param['apikey']:
        log("Loading credentials from .env")

        load_dotenv()

        encrypt_decrypt_with_aws_kms = os.getenv('ENCRYPT_DECRYPT_WITH_AWS_KMS')
        encrypt_decrypt_with_aws_kms = True if encrypt_decrypt_with_aws_kms=='Y' else False
        
        api_key : str = str(os.getenv('APIKEY'))
        secret : str = str(os.getenv('SECRET'))
        passphrase : str = str(os.getenv('PASSPHRASE'))
    else:
        log("Loading credentials from command line args")

        encrypt_decrypt_with_aws_kms = param['encrypt_decrypt_with_aws_kms']
        api_key : str = param['apikey']
        secret : str = param['secret']
        passphrase : str = param['passphrase']

    if encrypt_decrypt_with_aws_kms:
        aws_kms_key_id = str(os.getenv('AWS_KMS_KEY_ID'))

        aws_kms = AwsKmsUtil(key_id=aws_kms_key_id, profile_name=None)
        api_key = aws_kms.decrypt(api_key.encode())
        secret = aws_kms.decrypt(secret.encode())
        if passphrase:
            passphrase = aws_kms.decrypt(passphrase.encode())


    exchange : Union[AnyExchange, None] = await async_instantiate_exchange(
        gateway_id=gateway_id,
        api_key=api_key,
        secret=secret,
        passphrase=passphrase,
        default_type=param['default_type'],
        rate_limit_ms=param['rate_limit_ms'],
        exchange_specific_options=param['exchange_specific_options'] if 'exchange_specific_options' in param else None,
        verbose=param['verbose'],
        pass_aiohttp_session=param['pass_aiohttp_session']
    )
    if exchange:
        markets = await exchange.load_markets() 
        market = markets[_ticker]
        multiplier = market['contractSize'] if 'contractSize' in market and market['contractSize'] else 1

        balances = await exchange.fetch_balance() 
        log(f"Balances: {json.dumps(balances, indent=4)}") 
        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} strategy {TargetStrategy.__name__} starting", message=balances['total'] if not param['privacy_first'] else f"{param['gateway_id']} started", footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

        # Lambdas preparation
        order_notional_adj_func_sig = inspect.signature(order_notional_adj_func)
        order_notional_adj_func_params = order_notional_adj_func_sig.parameters.keys()
        allow_entry_initial_func_sig = inspect.signature(allow_entry_initial_func)
        allow_entry_initial_func_params = allow_entry_initial_func_sig.parameters.keys()
        allow_entry_final_func_sig = inspect.signature(allow_entry_final_func)
        allow_entry_final_func_params = allow_entry_final_func_sig.parameters.keys()
        sl_adj_func_sig = inspect.signature(sl_adj_func)
        sl_adj_func_params = sl_adj_func_sig.parameters.keys()
        trailing_stop_threshold_eval_func_sig = inspect.signature(trailing_stop_threshold_eval_func)
        trailing_stop_threshold_eval_func_params = trailing_stop_threshold_eval_func_sig.parameters.keys() 
        tp_eval_func_sig = inspect.signature(tp_eval_func)
        tp_eval_func_params = tp_eval_func_sig.parameters.keys()   

        # Trigger candles providers
        def _trigger_producers(
            redis_client : StrictRedis, 
            exchange_tickers : List, 
            candles_partition_assign_topic : str):
            # https://redis.io/commands/publish/
            redis_client.publish(channel=candles_partition_assign_topic, message=json.dumps(exchange_tickers).encode('utf-8'))
        
        if hi_candles_provider_topic:
            _trigger_producers(redis_client, [ f"{provider_exchange if provider_exchange else exchange_name}|{_provider_ticker}" ], hi_candles_provider_topic)
        else:
            log(f"hi_candles_provider_topic not specified, no hi_candles_provider triggering.")
        
        if lo_candles_provider_topic:
            _trigger_producers(redis_client, [ f"{provider_exchange if provider_exchange else exchange_name}|{_provider_ticker}" ], lo_candles_provider_topic)
        else:
            log(f"lo_candles_provider_topic not specified, no lo_candles_provider triggering.")

        if orderbooks_provider_topic:
            _trigger_producers(redis_client, [ f"{provider_exchange if provider_exchange else exchange_name}|{_provider_ticker}" ], orderbooks_provider_topic)
        else:
            log(f"orderbooks_provider_topic not specified, no orderbooks_provider triggering.")

        if param['start_timestamp_ms']:
            while datetime.now().timestamp() < int(param['start_timestamp_ms']/1000):
                log(f"Waiting to start at {datetime.fromtimestamp(int(param['start_timestamp_ms']/1000))}")
                time.sleep(10)
        else:
            log(f"Strategy starting immediately.")

        input('Hit any key to start strategy.')

        # Load cached positions from disk, if any
        if os.path.exists(position_cache_file_name.replace("$GATEWAY_ID$", gateway_id)) and os.path.getsize(position_cache_file_name.replace("$GATEWAY_ID$", gateway_id))>0:
            pd_position_cache = pd.read_csv(position_cache_file_name.replace("$GATEWAY_ID$", gateway_id))
            pd_position_cache.drop(pd_position_cache.columns[pd_position_cache.columns.str.contains('unnamed',case = False)],axis = 1, inplace = True)
            pd_position_cache.replace([np.nan], [None], inplace=True)

            pd_position_cache = pd_position_cache[POSITION_CACHE_COLUMNS]

        if os.path.exists(orderhist_cache_file_name.replace("$GATEWAY_ID$", gateway_id)) and os.path.getsize(orderhist_cache_file_name.replace("$GATEWAY_ID$", gateway_id))>0:
            orderhist_cache = pd.read_csv(orderhist_cache_file_name.replace("$GATEWAY_ID$", gateway_id))
            orderhist_cache.drop(orderhist_cache.columns[orderhist_cache.columns.str.contains('unnamed',case = False)],axis = 1, inplace = True)
            orderhist_cache.replace([np.nan], [None], inplace=True)

            if 'datetime' in orderhist_cache.columns:
                orderhist_cache['datetime'] = pd.to_datetime(orderhist_cache['datetime'])

        block_entries : bool = False
        block_entry_reason : str = None
        in_window : bool = False
        any_entry : bool = False
        any_exit : bool = False
        other_cache_updates : bool = False
        any_target_adj : bool = False
        hi_row, hi_row_tm1 = None, None
        lo_row, lo_row_tm1 = None, None
        effective_tp_trailing_percent : float = param['default_effective_tp_trailing_percent']
        this_ticker_open_trades : List[Dict] = []

        loop_counter : int = 0
        loop_start : datetime = datetime.now()
        loop_elapsed_sec : int = 0
        loop_duration_sec_history: List[float] = []
        reversal : bool = False
        tp : bool = False
        sl : bool = False
        tp_max_percent : float  = param['tp_max_percent']
        tp_min_percent : float  = param['tp_min_percent']
        sl_hard_percent : float = param['sl_hard_percent']
        level_granularity : float = param['level_granularity']
        executed_position = None
        position_break : bool = False
        keep_looping : bool = True
        lo_row_timestamp_ms : int = 0
        lo_candles_interval_rolled : bool = True
        strategy_specific_data_cache : Dict[str, Any] = {} # passed to strategy_base.stage_strat_specific_preentry_data

        columns_type_initialized : bool = False

        command_trigger_update : bool = False
        command_block : bool = False # CAUTION: Don't re-initialize every loop!

        impacting_economic_calendars = None
        s_impacting_economic_calendars = None

        connectivity_errors = []
        generic_errors = {}

        while keep_looping:
            try:
                if loop_counter>0:
                    loop_elapsed_sec = round((datetime.now() - loop_start).total_seconds(), 2)
                    loop_duration_sec_history.append(loop_elapsed_sec)
                loop_start = datetime.now()

                any_entry, any_exit, any_target_adj, other_cache_updates = False, False, False, False

                utc_now : datetime = datetime.now(timezone.utc)
                utc_now_tzaware : datetime = utc_now.replace(tzinfo=timezone.utc)
                dt_now : datetime = datetime.now()
                
                # command_block is remembered across iterations of the main while loop.
                block_entries = False if not command_block else True
                block_entry_reason = None if not command_block else f"Command block"

                command_trigger_update = False

                dt_targettz = datetime.fromtimestamp(dt_now.timestamp(), tz=ZoneInfo(param['rolldate_tz']))
                today_dayofweek = dt_targettz.weekday()

                delta_hour = int(
                                    (dt_targettz.replace(tzinfo=None) - dt_now).total_seconds()/3600
                                )

                active_trading_regions = timestamp_to_active_trading_regions(dt_now.timestamp()*1000)
                
                log(f"rolldate_tz: {param['rolldate_tz']}, dt_now (local): {dt_now}, dt_targettz: {dt_targettz}, delta_hour: {delta_hour}, today_dayofweek: {today_dayofweek}, active_trading_regions: {active_trading_regions}")
                
                if param['trading_window_start'] and param['trading_window_end']:
                    trading_window : Dict[str, str] = {
                        'start' : param['trading_window_start'],
                        'end' : param['trading_window_end']
                    }
                    parsed_trading_window = parse_trading_window(dt_targettz, trading_window)
                    if in_window!=parsed_trading_window['in_window']:
                        trading_window_notification_msg = "Entering trading window." if not in_window else "Exiting trading window."
                        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} {_ticker} {trading_window_notification_msg}.", message=trading_window, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                    in_window = parsed_trading_window['in_window']
                    if not parsed_trading_window['in_window']:
                        block_entries = True
                        if not s_impacting_economic_calendars:
                            block_entry_reason = f"Outside trading window"
                            log(f"Block entries: {block_entry_reason}")

                    log(f"trading_window start({param['rolldate_tz']}): {param['trading_window_start']}, end: {param['trading_window_end']}, in_window: {parsed_trading_window['in_window']}")
                else:
                    log(f"No trading window specified")

                if algo_param['params_config'] and 'utc_entry_hours' in algo_param['params_config']:
                    permissible_utc_hours = algo_param['params_config']['utc_entry_hours'][str(utc_now.weekday())]
                    _permissible_utc_hours = [ 
                        datetime(utc_now.year, utc_now.month, utc_now.day, utc_hour).replace(tzinfo=timezone.utc) 
                            for utc_hour 
                            in permissible_utc_hours
                    ]
                    permissible_local_hours = [ 
                        utc_hour.astimezone(ZoneInfo(param['rolldate_tz'])).hour 
                            for utc_hour in _permissible_utc_hours]
                    print(f"permissible_local_hours ({param['rolldate_tz']}): {permissible_local_hours}")
                    if utc_now.hour not in permissible_utc_hours:
                        block_entries = True
                        if not s_impacting_economic_calendars:
                            block_entry_reason = f"Outside permissible trading hours ({param['rolldate_tz']}): {permissible_local_hours}"
                            log(f"Block entries: {block_entry_reason}")

                if (loop_counter%10==0):
                    if full_economic_calendars_topic:
                        full_economic_calendars = fetch_economic_events(redis_client, full_economic_calendars_topic)
                        if full_economic_calendars:
                            impacting_economic_calendars = [ x for x in full_economic_calendars 
                                                                if x['event_code'] in param['mapped_event_codes']  
                                                                and x['region'] in param['mapped_regions']
                                                            ]
                            if impacting_economic_calendars:
                                impacting_economic_calendars =  [ x for x in impacting_economic_calendars 
                                                                    if(
                                                                        (x['calendar_item_timestamp_ms'] - datetime.now().timestamp()*1000)>0 # Incoming events
                                                                        and (x['calendar_item_timestamp_ms'] - datetime.now().timestamp()*1000) < num_intervals_current_ecoevents_ms
                                                                    ) or (
                                                                        (x['calendar_item_timestamp_ms'] - datetime.now().timestamp()*1000)<0 # Passed events
                                                                        and (datetime.now().timestamp()*1000 - x['calendar_item_timestamp_ms']) < num_intervals_current_ecoevents_ms/3 
                                                                    )
                                                                ]
                                s_impacting_economic_calendars = " ".join([ x['event_code'] if x['event_code']!='manual_event' else x['event'] for x in impacting_economic_calendars ])
                            else:
                                impacting_economic_calendars = None
                                s_impacting_economic_calendars = None

                        log(f"full_economic_calendars #rows: {len(full_economic_calendars) if full_economic_calendars else 0}")
                        log(f"impacting_economic_calendars #rows: {len(impacting_economic_calendars) if impacting_economic_calendars else 0} {s_impacting_economic_calendars}.")
                        
                    if param['block_entry_impacting_events'] and impacting_economic_calendars:
                        block_entries = True
                        block_entry_reason = f"Incoming events"
                        log(f"Block entries: {block_entry_reason}")
                
                if ticker_change_map:
                    old_ticker= get_old_ticker(_ticker, ticker_change_map)
                    if old_ticker:
                        ticker_change_mapping = get_ticker_map(reference_ticker, ticker_change_map)
                        ticker_change_cutoff_sec = int(ticker_change_mapping['cutoff_ms']) / 1000
                        if datetime.now().timestamp()<ticker_change_cutoff_sec:
                            _ticker = old_ticker

                command_messages = redis_client.get(command_topic)
                if command_messages:
                    command_messages = command_messages.decode('utf-8')
                    commands = json.loads(command_messages)
                    filtered_commands = [ 
                                command for command in commands 
                                if (datetime.now().timestamp() - int(command['recv_timestamp_ms']/1000) <= 15) and (command['target']=='all' or command['target']==param['gateway_id']) 
                            ]
                    print("filtered_commands: ")
                    print(filtered_commands)

                    if any([ command for command in filtered_commands if command['command']=='status']):
                        command_trigger_update = True

                    if any([ command for command in filtered_commands if command['command']=='terminate']):
                        keep_looping = False

                        dispatch_notification(
                                title=f"{param['current_filename']} {param['gateway_id']} #terminate", 
                                message="Terminate command received! Exiting!", 
                                footer=param['notification']['footer'], 
                                params=notification_params, 
                                log_level=LogLevel.CRITICAL, 
                                logger=logger
                            )
                    
                    block_command = [ command for command in filtered_commands if command['command']=='block' ]
                    block_command = block_command[-1] if any(block_command) else None
                    unblock_command = [ command for command in filtered_commands if command['command']=='unblock' ]
                    unblock_command = unblock_command[-1] if any(unblock_command) else None
                    if block_command and not unblock_command:
                        if not command_block:
                            dispatch_notification(
                                title=f"{param['current_filename']} {param['gateway_id']} #block", 
                                message=block_command, 
                                footer=param['notification']['footer'], 
                                params=notification_params, 
                                log_level=LogLevel.CRITICAL, 
                                logger=logger
                            )

                        command_block = True

                    elif not block_command and unblock_command:
                        if command_block:
                            dispatch_notification(
                                title=f"{param['current_filename']} {param['gateway_id']} #unblock", 
                                message=unblock_command, 
                                footer=param['notification']['footer'], 
                                params=notification_params, 
                                log_level=LogLevel.CRITICAL, 
                                logger=logger
                            )

                        command_block = False

                    elif block_command and unblock_command:
                        if unblock_command['msg_timestamp_ms']>block_command['msg_timestamp_ms']:
                            if command_block:
                                dispatch_notification(
                                    title=f"{param['current_filename']} {param['gateway_id']} #unblock", 
                                    message=unblock_command, 
                                    footer=param['notification']['footer'], 
                                    params=notification_params, 
                                    log_level=LogLevel.CRITICAL, 
                                    logger=logger
                                )

                            command_block = False

                        else:
                            command_block = True

                            if not command_block:
                                dispatch_notification(
                                    title=f"{param['current_filename']} {param['gateway_id']} #block", 
                                    message=block_command, 
                                    footer=param['notification']['footer'], 
                                    params=notification_params, 
                                    log_level=LogLevel.CRITICAL, 
                                    logger=logger
                                )

                    else:
                        pass # NO CHANGE! No recent commands issued? Prev commands remembered by variable 'command_block' initialized to False before the loop.

                    if command_block:
                        block_entries = True
                        block_entry_reason = f"Command block"

                key = _ticker # aliases

                # Ticker changes, delisting handling
                if (loop_counter%10==0):
                    markets = await exchange.load_markets() 
                    market = markets[_ticker]
                    multiplier = market['contractSize'] if 'contractSize' in market and market['contractSize'] else 1

                position_cache_row = pd_position_cache.loc[(pd_position_cache.exchange==exchange_name) & (pd_position_cache.ticker==_ticker)]
                if position_cache_row.shape[0]==0:
                    position_cache_row = {
                        'exchange': exchange_name,
                        'ticker' : _ticker,

                        'status' : PositionStatus.UNDEFINED.name,
                        
                        'pos' : None, 
                        'pos_usdt' : None,
                        'multiplier' : multiplier,

                        'created' : None,
                        'trade_age_num_intervals' : None,
                        'tp_min_crossed' : None,
                        'closed' : None,

                        'pos_entries' : [],
                        
                        'tp_min_percent' : algo_param['tp_min_percent'],
                        'tp_max_percent' : algo_param['tp_max_percent'],
                        'sl_hard_percent' : algo_param['sl_hard_percent'],

                        'entry_px' : None,
                        'tp_max_target' : None,
						'tp_min_target' : None,
                        'sl_price' : None,
                        'max_pnl_potential_bps' : None,
                        'close_px' : None,

                        'ob_mid' : None,
                        'spread_bps' : None,
                        'ob_best_bid' : None,
                        'ob_best_ask' : None,
                        
                        'unreal_live' : 0.0,
						'max_unreal_live' : 0.0,
                        'max_pain' : 0.0,
                        'max_recovered_pnl' : 0.0,
                        'pnl_live_bps' : 0.0,
                        'pnl_open_bps' : 0.0,
						'max_unreal_live_bps' : 0.0,
                        'max_unreal_open_bps' : 0.0,
                        
                        'running_sl_percent_hard' : param['sl_hard_percent'],
                        'sl_trailing_min_threshold_crossed' : False,
                        'sl_percent_trailing' : param['sl_percent_trailing'],
                        'effective_tp_trailing_percent' : param['default_effective_tp_trailing_percent'],
                        'loss_trailing' : 0.0
                    }
                    position_cache_row.update({ind: None for ind in strategy_indicators})
                    pd_position_cache = pd.concat([pd_position_cache, pd.DataFrame([position_cache_row])], axis=0, ignore_index=True)
                    position_cache_row = pd_position_cache.loc[(pd_position_cache.exchange==exchange_name) & (pd_position_cache.ticker==_ticker)]

                position_cache_row = position_cache_row.iloc[0]

                '''
                TypeError Fixes, examples.
                    Error: Invalid value '0.15255000000000002' for dtype 'int64' <class 'TypeError'>
                    Error: Invalid value '2026-03-01 13:55:00.123456' for dtype 'str'. Value should be a string or missing value, got 'datetime' instead. <class 'TypeError'> Invalid value
                Seems these TypeError's depends on python/pandas versions.
                '''
                if not columns_type_initialized:
                    columns_type_initialized = True # Do this only once
                    
                    pd_position_cache['created'] = pd_position_cache['created'].astype(object)
                    pd_position_cache['tp_min_crossed'] = pd_position_cache['tp_min_crossed'].astype(object)
                    pd_position_cache['closed'] = pd_position_cache['closed'].astype(object)
                    pd_position_cache['pos_entries'] = pd_position_cache['pos_entries'].astype(object)
                    
                    pd_position_cache['unreal_live'] = pd_position_cache['unreal_live'].astype('float64')
                    pd_position_cache['max_unreal_live'] = pd_position_cache['max_unreal_live'].astype('float64')
                    pd_position_cache['max_pain'] = pd_position_cache['max_pain'].astype('float64')
                    pd_position_cache['max_recovered_pnl'] = pd_position_cache['max_recovered_pnl'].astype('float64')
                    pd_position_cache['pnl_live_bps'] = pd_position_cache['pnl_live_bps'].astype('float64')
                    pd_position_cache['pnl_open_bps'] = pd_position_cache['pnl_open_bps'].astype('float64')
                    pd_position_cache['max_unreal_live_bps'] = pd_position_cache['max_unreal_live_bps'].astype('float64')
                    pd_position_cache['max_unreal_open_bps'] = pd_position_cache['max_unreal_open_bps'].astype('float64')
                    pd_position_cache['loss_trailing'] = pd_position_cache['loss_trailing'].astype('float64')
                    pd_position_cache['running_sl_percent_hard'] = pd_position_cache['running_sl_percent_hard'].astype('float64')

                # Note: arrow.get will populate tzinfo
                pos = position_cache_row['pos'] if position_cache_row['pos'] else 0 # For shorts, this is negative.
                pos_usdt = position_cache_row['pos_usdt'] if position_cache_row['pos_usdt'] else 0 # For shorts, this is negative.
                pos_status = position_cache_row['status']

                if pos==0 and pos_status==PositionStatus.OPEN.name:
                    pos_status = PositionStatus.CLOSED.name
                    pd_position_cache.loc[position_cache_row.name, 'status'] = pos_status

                if abs(pos_usdt)<=param['residual_pos_usdt_threshold'] and pos_status==PositionStatus.OPEN.name:
                    # @todo: Should we reset pos and pos_usdt to zero here? Reconcile with exchange/broker?
                    pos_status = PositionStatus.CLOSED.name
                    pd_position_cache.loc[position_cache_row.name, 'status'] = pos_status 

                    dispatch_notification(
                        title=f"{param['current_filename']} {param['gateway_id']} Residual position (< ${param['residual_pos_usdt_threshold']}) marked closed. Please reconcille with exchange/broker, and if you'd need to fix position cache?", 
                        message=f"pos: {pos}, pos_usdt: {pos_usdt} <= {param['residual_pos_usdt_threshold']}. Residuals generally comes from order notional vs slicing.", 
                        footer=param['notification']['footer'], 
                        params=notification_params, 
                        log_level=LogLevel.CRITICAL, 
                        logger=logger
                    )

                    other_cache_updates = True # persists changes to pd_position_cache
                    
                pos_created = position_cache_row['created']
                pos_created = arrow.get(pos_created).datetime if pos_created and isinstance(pos_created, str) else pos_created
                total_sec_since_pos_created = INVALID
                trade_age_num_intervals = None
                if pos_created:
                    pos_created = pos_created.replace(tzinfo=None)
                    total_sec_since_pos_created = (dt_now - pos_created).total_seconds()
                    trade_age_num_intervals = int(total_sec_since_pos_created*1000 / lo_interval_ms)
                    pd_position_cache.loc[position_cache_row.name, 'trade_age_num_intervals'] = trade_age_num_intervals
                
                pos_tp_min_crossed = position_cache_row['tp_min_crossed']
                pos_tp_min_crossed = arrow.get(pos_tp_min_crossed).datetime if pos_tp_min_crossed and isinstance(pos_tp_min_crossed, str) else pos_tp_min_crossed
                if pos_tp_min_crossed:
                    pos_tp_min_crossed = pos_tp_min_crossed.replace(tzinfo=None)

                pos_closed = position_cache_row['closed']
                pos_closed = arrow.get(pos_closed).datetime if pos_closed and isinstance(pos_closed, str) else pos_closed
                if pos_closed:
                    pos_closed = pos_closed.replace(tzinfo=None)
                pos_side = OrderSide.UNDEFINED
                if pos_status!=PositionStatus.UNDEFINED.name:
                    pos_side = OrderSide.BUY if pos and pos>0 else OrderSide.SELL

                '''
                This condition is to block re-entry on same candle.
                lo_row_timestamp_ms is timestamp_ms of latest lo row, which is initialized to zero on start.
                '''
                if pos_closed and pos_status==PositionStatus.CLOSED.name and lo_row_timestamp_ms!=0:
                    total_ms_elapsed_since_lo_interval_rolled = int((datetime.now().timestamp()*1000 - lo_row_timestamp_ms))
                    log(f"total_ms_elapsed_since_lo_interval_rolled: {total_ms_elapsed_since_lo_interval_rolled:,} (~{int(total_ms_elapsed_since_lo_interval_rolled/1000/60):,} min)")
                    if (total_ms_elapsed_since_lo_interval_rolled < lo_interval_ms) and (pos_closed.timestamp()*1000)>lo_row_timestamp_ms:
                        block_entries = True
                        block_entry_reason = f"recent TP, block re-entry within same lo candle"
                        log(f"Block entries: {block_entry_reason}")

                if pos_status==PositionStatus.SL.name:
                    total_ms_elapsed_since_sl = int((datetime.now() - pos_closed).total_seconds() *1000)
                    log(f"sl_num_intervals_delay: {param['sl_num_intervals_delay']}, min_sl_age_ms: {min_sl_age_ms:,}, total_ms_elapsed_since_sl: {total_ms_elapsed_since_sl:,} (~{int(total_ms_elapsed_since_sl/1000/60):,} min)")
                    if total_ms_elapsed_since_sl < min_sl_age_ms:
                        block_entries = True
                        block_entry_reason = f"recent SL"
                        log(f"Block entries: {block_entry_reason}")

                pos_entries = position_cache_row['pos_entries']
                if isinstance(pos_entries, str):
                    datetime_strings = re.findall(r'datetime\.datetime\(([^)]+)\)', pos_entries)
                    
                    pos_entries = []
                    for dt_str in datetime_strings:
                        dt_parts = [int(part.strip()) for part in dt_str.split(',')]
                        if len(dt_parts) == 7:
                            pos_entries.append(datetime(*dt_parts)) 
                        elif len(dt_parts) == 6:
                            pos_entries.append(datetime(*dt_parts, microsecond=0))
                num_pos_entries = len(pos_entries) if pos_entries else 0
                
                entry_px = position_cache_row['entry_px']
                tp_max_target = position_cache_row['tp_max_target']
                tp_min_target = position_cache_row['tp_min_target']
                sl_price = position_cache_row['sl_price']
                max_pnl_potential_bps = position_cache_row['max_pnl_potential_bps']
                close_px = position_cache_row['close_px']

                if lo_row_tm1 is not None:
                    kwargs = {k: v for k, v in locals().items() if k in trailing_stop_threshold_eval_func_params}
                    trailing_stop_threshold_eval_func_result = trailing_stop_threshold_eval_func(**kwargs)
                    tp_min_percent = trailing_stop_threshold_eval_func_result['tp_min_percent']
                    tp_max_percent = trailing_stop_threshold_eval_func_result['tp_max_percent']

                # targets adjustments: Potential parameter changes after re-start with existing position, comparison is always position cache vs running values (which comes from lambda, not algo_param! lambdas can change these)
                pos_cache_target = round(position_cache_row['tp_min_percent'], 5)
                runing_target = round(tp_min_percent, 5)
                adj_diff_bps = (pos_cache_target/runing_target-1)*10000 if pos_cache_target>runing_target else (runing_target/pos_cache_target-1)*10000
                if adj_diff_bps>1: # change at least 1 bps
                    log(f"Parameter changed position cache vs running values? running tp_min_percent: {tp_min_percent}, position_cache_row['tp_min_percent']: {position_cache_row['tp_min_percent']}, algo_param['tp_min_percent']: {algo_param['tp_min_percent']}")
                    pd_position_cache.loc[position_cache_row.name, 'tp_min_percent'] = tp_min_percent

                    if tp_min_target:
                        any_target_adj = True
                        original_tp_min_target = tp_min_target
                        if pos_side == OrderSide.BUY:
                            tp_min_target = entry_px * (1 + tp_min_percent/100)
                        else:
                            tp_min_target = entry_px * (1 - tp_min_percent/100)
                        pd_position_cache.loc[position_cache_row.name, 'tp_min_target'] = tp_min_target
                        log(f"tp_min_target adjusted from parameter change, original_tp_min_target: {original_tp_min_target}, updated tp_min_target: {tp_min_target}")

                pos_cache_target = round(position_cache_row['tp_max_percent'], 5)
                runing_target = round(tp_max_percent, 5)
                adj_diff_bps = (pos_cache_target/runing_target-1)*10000 if pos_cache_target>runing_target else (runing_target/pos_cache_target-1)*10000
                if adj_diff_bps>1: # change at least 1 bps
                    log(f"Parameter changed position cache vs running values? running tp_max_percent: {tp_max_percent}, position_cache_row['tp_max_percent']: {position_cache_row['tp_max_percent']}, algo_param['tp_max_percent']: {algo_param['tp_max_percent']}")
                    pd_position_cache.loc[position_cache_row.name, 'tp_max_percent'] = tp_max_percent

                    if tp_max_target:
                        any_target_adj = True
                        orignal_tp_max_target = tp_max_target
                        if pos_side == OrderSide.BUY:
                            tp_max_target = entry_px * (1 + tp_max_percent/100)
                        else:
                            tp_max_target = entry_px * (1 - tp_max_percent/100)
                        pd_position_cache.loc[position_cache_row.name, 'tp_max_target'] = tp_max_target
                        pd_position_cache.loc[position_cache_row.name, 'max_pnl_potential_bps'] = tp_max_percent * 100

                        log(f"tp_max_percent adjusted from parameter change, orignal_tp_max_target: {orignal_tp_max_target}, updated tp_max_target: {tp_max_target}")

                pos_cache_target = round(position_cache_row['sl_hard_percent'], 5)
                runing_target = round(sl_hard_percent, 5)
                adj_diff_bps = (pos_cache_target/runing_target-1)*10000 if pos_cache_target>runing_target else (runing_target/pos_cache_target-1)*10000
                if adj_diff_bps>1: # change at least 1 bps
                    log(f"Parameter changed position cache vs running values? running sl_hard_percent: {sl_hard_percent}, position_cache_row['sl_hard_percent']: {position_cache_row['sl_hard_percent']}, algo_param['sl_hard_percent']: {algo_param['sl_hard_percent']}")
                    pd_position_cache.loc[position_cache_row.name, 'sl_hard_percent'] = sl_hard_percent

                    if sl_price:
                        any_target_adj = True
                        original_sl_price = sl_price
                        if pos_side == OrderSide.BUY:
                            sl_price = entry_px * (1 - sl_hard_percent/100)
                        else:
                            sl_price = entry_px * (1 + sl_hard_percent/100)
                        pd_position_cache.loc[position_cache_row.name, 'sl_price'] = sl_price
                        pd_position_cache.loc[position_cache_row.name, 'running_sl_percent_hard'] = sl_hard_percent

                        log(f"sl_hard_percent adjusted from parameter change, original_sl_price: {original_sl_price}, updated sl_price: {sl_price}")
                
                unreal_live = position_cache_row['unreal_live']
                max_unreal_live = position_cache_row['max_unreal_live']
                max_pain = position_cache_row['max_pain']
                max_recovered_pnl = position_cache_row['max_recovered_pnl']
                pnl_live_bps = position_cache_row['pnl_live_bps']
                pnl_open_bps = position_cache_row['pnl_open_bps']
                max_unreal_live_bps = position_cache_row['max_unreal_live_bps']
                max_unreal_open_bps = position_cache_row['max_unreal_open_bps']

                running_sl_percent_hard = position_cache_row['running_sl_percent_hard']
                sl_trailing_min_threshold_crossed = position_cache_row['sl_trailing_min_threshold_crossed']
                # No need read 'sl_percent_trailing' off position_cache_row, it's a static param.
                effective_tp_trailing_percent = position_cache_row['effective_tp_trailing_percent']
                loss_trailing = position_cache_row['loss_trailing']

                pnl_percent_notional = pnl_open_bps/100
                max_pain_percent_notional = max_pain / pos_usdt * 100 if pos_usdt!=0 else 0
                max_recovered_pnl_percent_notional = max_recovered_pnl / pos_usdt * 100 if pos_usdt!=0 else 0

                if any_target_adj and pos_usdt!=0:
                    any_target_adj = False
                    
                    tp_max_pnl_est = abs(pos_usdt) * tp_max_percent/100
                    tp_min_pnl_est = abs(pos_usdt) * tp_min_percent/100
                    sl_pnl_est = abs(pos_usdt) * running_sl_percent_hard/100
                    
                    target_adj_details = {
                        'tp_min_percent (running)' : tp_min_percent,
                        'tp_max_percent (running)' : tp_max_percent,
                        'sl_hard_percent (running)' : sl_hard_percent,
                        
                        'tp_min_percent (from algo_param)' : algo_param['tp_min_percent'],
                        'tp_max_percent (from algo_param)' : algo_param['tp_max_percent'],
                        'sl_hard_percent (from algo_param)' : algo_param['sl_hard_percent'],

                        'tp_min_target' : tp_min_target,
                        'tp_max_target' : tp_max_target,
                        'sl_price'  : sl_price,
                        
                        'tp_max_pnl_est' : tp_max_pnl_est if not param['privacy_first'] else "---",
                        'tp_min_pnl_est' : tp_min_pnl_est if not param['privacy_first'] else "---",
                        'sl_pnl_est' : sl_pnl_est if not param['privacy_first'] else "---"
                    }

                    log(f"#target_adj {pformat(target_adj_details, indent=2, width=100)}")
                    # algo_param tp_min_percent, tp_max_percent, sl_hard_percent == -1 indicates dynamic targets from lambda, don't dispatch #target_adj notification
                    if not (algo_param['tp_min_percent']==-1 or algo_param['tp_max_percent']==-1 or algo_param['sl_hard_percent']==-1):
                        dispatch_notification(title=f"#target_adj {param['current_filename']} {param['gateway_id']} Target adjustment. {_ticker}", message=target_adj_details, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                '''
                RECON block
                Case 1. Local cache has position, and different from exchange.
                Case 2. Exchange has position, but local cache doesn't.

                'fetch_position' is for perpetual. 
                    If you long, you'd see side = 'long' 
                    If you short, you'd see side = 'short'
                    'contracts' and 'notional' is always positive number.

                Example for a short,
                    'id': None
                    'symbol': 'BTC/USDT:USDT'
                    'timestamp': ...
                    'datetime': '...'
                    'lastUpdateTimestamp': ... (13 digits integer, in ms)
                    'initialMargin': 91.77863881
                    'initialMarginPercentage': 0.1005108176234939
                    'maintenanceMargin': 5.11374881
                    'maintenanceMarginPercentage': 0.005600290881174695
                    'entryPrice': 95312.2
                    'notional': 913.122
                    'leverage': 10.0
                    'unrealizedPnl': 0.86
                    'realizedPnl': None
                    'contracts': 0.01
                    'contractSize': 1.0
                    'marginRatio': None
                    'liquidationPrice': None
                    'markPrice': 91226.2
                    'lastPrice': None
                    'collateral': 0.0
                    'marginMode': None
                    'side': 'short'
                    'percentage': None
                    'stopLossPrice': None
                    'takeProfitPrice': None
                    'hedged': False

                For spots/margin trading, you should use 'fetch_balance' instsead. If you short you'd see:
                    BTC: { free: -5.2, total: -5.2 })
                '''
                position_from_exchange = None

                @retry(num_attempts=5, pause_between_retries_ms=3000)
                async def _fetch_position(exchange, ticker):
                    position_from_exchange = await exchange.fetch_position(ticker) 
                    return position_from_exchange

                try:
                    if param['fetch_position_with_retry']:
                        position_from_exchange = await _fetch_position(exchange, _ticker)
                    else:
                        position_from_exchange = await exchange.fetch_position(_ticker)
                except NullResponse:
                    position_from_exchange = None
                    log(f"No existing position on {_ticker}.")

                except NotSupported:
                    positions_from_exchange = await exchange.fetch_positions()
                    if positions_from_exchange:
                        position_from_exchange = [ pos for pos in positions_from_exchange if pos['symbol']==_ticker ]
                        if position_from_exchange:
                            position_from_exchange = position_from_exchange[-1]

                
                position_from_exchange_base_ccy = 0
                position_break_diff_bps = 0
                if exchange.options['defaultType']!='spot': 
                    if position_from_exchange:
                        position_from_exchange_num_contracts = position_from_exchange['contracts']
                        if position_from_exchange['side']=='short':
                            position_from_exchange_num_contracts = position_from_exchange_num_contracts *-1 if position_from_exchange_num_contracts>0 else position_from_exchange_num_contracts

                        position_from_exchange_base_ccy  = position_from_exchange_num_contracts * multiplier

                    if pos and position_from_exchange_base_ccy!=pos:
                        # Case 1. Local cache has position, and different from exchange
                        position_break_diff_in_base_ccy = abs(position_from_exchange_base_ccy-pos)
                        position_break_diff_bps = position_break_diff_in_base_ccy/pos * 10000 # If you closed position via Exchange GUI for example, position_break_diff_bps will be 10000 bps, or 100%.
                        if abs(position_break_diff_bps)>algo_param['max_position_break_diff_bps'] and abs(pos_usdt)>=param['residual_pos_usdt_threshold']:
                            block_entry_reason = f"#posbreak! Local cache has position, and different from exchange. local cache: {pos}, , pos_usdt: {pos_usdt}, exchange: {position_from_exchange_base_ccy}, position_break_diff_bps: {position_break_diff_bps:,.2f}, position_break_diff_in_base_ccy: {position_break_diff_in_base_ccy}. Check partial order cancels? slicing/rounding?"
                            log(f"Block entries: {block_entry_reason}")

                            if not position_break:
                                # Only send notification on first time break detected, don't flood the notification channel
                                dispatch_notification(title=f"#posbreak {param['current_filename']} {param['gateway_id']} Position break! {_ticker}", message=block_entry_reason, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                            position_break = True # Set to True after notification dispatched only ONCE
                            block_entries = True
                            
                            '''
                            Manually closing position from Exchange GUI is one way traders can intervene, it's the atomic last resort. 
                            We want to make sure this works very reliably: If you manually close position: strategy_executor must stop entirely.
                            a) no further entry
                            b) strategy_executor will not try to further close position ("reduce_only" may not work in some exchanges? brokers? Just in case ...)
                                This also means strategy_executor will NOT further monitor/manage your position.
                            '''
                            keep_looping = False
                            
                        else:
                            position_break = False # Unlike block_entries reset every loop, position_break need be reset here.

                    elif position_from_exchange_base_ccy and not pos:
                        # Case 2. Exchange has position, but local cache doesn't.
                        if param['amount_base_ccy']: # First iteration param['amount_base_ccy'] may still be null before mid is fetched
                            position_break_diff_bps = round(position_from_exchange_base_ccy/param['amount_base_ccy'], 2) * 10000 if param['amount_base_ccy'] else 0
                            block_entry_reason = f"#posbreak! Exchange has position, but local cache doesn't. position_from_exchange_base_ccy: {position_from_exchange_base_ccy}, amount_base_ccy: {param['amount_base_ccy']}, position_break_diff_bps: {position_break_diff_bps:,.2f}, max_position_break_diff_bps: {algo_param['max_position_break_diff_bps']}. Check partial order cancels? slicing/rounding?"
                            log(f"Block entries: {block_entry_reason}")
                            if abs(position_break_diff_bps)>algo_param['max_position_break_diff_bps']:
                                if not position_break:
                                    # Only send notification on first time break detected, don't flood the notification channel
                                    dispatch_notification(title=f"#posbreak {param['current_filename']} {param['gateway_id']} Position break! {_ticker}", message=block_entry_reason, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                                position_break = True # Set to True after notification dispatched only ONCE
                                block_entries = True
                            
                log(f"recon_block position_from_exchange_base_ccy: {position_from_exchange_base_ccy}, pos: {pos}, pos_usdt: {round(pos_usdt, 2)}, pos_side: {pos_side.name}, pos_status: {pos_status}, position_break_diff_bps: {round(position_break_diff_bps, 2)}, max_position_break_diff_bps: {algo_param['max_position_break_diff_bps']}")

                hi_candles_valid, lo_candles_valid, orderbook_valid = False, False, False
                hi_candles_invalid_reason, lo_candles_invalid_reason = None, None
                trailing_candles = []

                pd_hi_candles_w_ta, pd_lo_candles_w_ta = None, None

                keys = [item.decode('utf-8') for item in redis_client.keys()] 
                if hi_candles_w_ta_topic in keys:
                    message = redis_client.get(hi_candles_w_ta_topic)
                    if message:
                        message = message.decode('utf-8')
                    hi_candles_w_ta = json.loads(message) if message else None
                    pd_hi_candles_w_ta = pd.read_json(StringIO(hi_candles_w_ta))
                    ts_series = pd_hi_candles_w_ta['timestamp_ms'].astype('int64')
                    ts_str_len = ts_series.astype(str).str.len()
                    pd_hi_candles_w_ta['timestamp_ms'] = np.where(
                        ts_str_len == 10, ts_series * 1000,
                        np.where(ts_str_len == 13, ts_series,
                        np.where(ts_str_len == 16, ts_series // 1000,
                        np.where(ts_str_len == 19, ts_series // 1_000_000, ts_series)))
                    )

                    _trailing_candles = pd_hi_candles_w_ta.tail(param['reversal_num_intervals'])
                    closed_trailing_candles = _trailing_candles.iloc[:-1].to_dict('records')
                    cutoff_ts = int((datetime.now().timestamp() - 60*60*24) * 1000)
                    
                    hi_row = pd_hi_candles_w_ta.iloc[-1]
                    hi_row_tm1 = pd_hi_candles_w_ta.iloc[-2]
                    candles_age = int(dt_now.timestamp() *1000 - hi_row['timestamp_ms'])
                    if candles_age < hi_interval_ms:
                        hi_candles_valid = True
                    else:
                        hi_candles_invalid_reason = f"stale candles. candles_age: {candles_age}, hi_interval_ms: {hi_interval_ms}, timestamp_ms: {hi_row['timestamp_ms']}"

                        hi_candles_valid = False
                        err_msg = {
                            'current_ts_ms' : int(dt_now.timestamp() *1000),
                            'hi_row_timestamp_ms' : int(hi_row['timestamp_ms']),
                            'candles_age' : int(candles_age),
                            'hi_interval_ms' : int(hi_interval_ms)
                        }
                        log(err_msg, LogLevel.CRITICAL)
                        # dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} Invalid hi_candles", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)
                else:
                    hi_candles_invalid_reason = f"missing hi candles."

                    hi_candles_valid = False
                    err_msg = f"hi candles missing, topic: {hi_candles_w_ta_topic}"
                    log(err_msg, LogLevel.CRITICAL)
                    if loop_counter>100: # Don't send alerts during startups
                        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} Invalid hi_candles", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)
                    
                if lo_candles_w_ta_topic in keys:
                    message = redis_client.get(lo_candles_w_ta_topic)
                    if message:
                        message = message.decode('utf-8')
                    lo_candles_w_ta = json.loads(message) if message else None
                    pd_lo_candles_w_ta = pd.read_json(StringIO(lo_candles_w_ta))
                    
                    ts_series = pd_lo_candles_w_ta['timestamp_ms'].astype('int64')
                    ts_str_len = ts_series.astype(str).str.len()
                    pd_lo_candles_w_ta['timestamp_ms'] = np.where(
                        ts_str_len == 10, ts_series * 1000,
                        np.where(ts_str_len == 13, ts_series,
                        np.where(ts_str_len == 16, ts_series // 1000,
                        np.where(ts_str_len == 19, ts_series // 1_000_000, ts_series)))
                    )

                    lo_row = pd_lo_candles_w_ta.iloc[-1]
                    lo_row_tm1 = pd_lo_candles_w_ta.iloc[-2]
                    candles_age = int(dt_now.timestamp() *1000 - lo_row['timestamp_ms'])
                    if candles_age < lo_interval_ms:
                        lo_candles_valid = True
                        lo_candles_interval_rolled = False
                        if lo_row['timestamp_ms']!=lo_row_timestamp_ms:
                            lo_row_timestamp_ms = lo_row['timestamp_ms']
                            lo_candles_interval_rolled = True

                        _trailing_candles = pd_lo_candles_w_ta.tail(param['reversal_num_intervals'])
                        closed_trailing_candles = _trailing_candles.iloc[:-1].to_dict('records')

                        '''
                        Closed candles are generally immutable. But they aren't. Late trade processing/amends can result in back-dated candles revisions. This happens more during fast markets.
                        However, impact from closed candles amends are just as big during quiet markets. For example signal can be above/below a simple VWAP. Small amends easier result in signal being on wrong side of the VWAP just as it would in fast markets. 
                        '''
                        if lo_candles_interval_rolled:
                            for closed_candle in closed_trailing_candles:
                                if closed_candle['timestamp_ms'] not in closed_lo_candles_cache:
                                    closed_lo_candles_cache[closed_candle['timestamp_ms']] = closed_candle
                        else:
                            for closed_candle in closed_trailing_candles:
                                if closed_candle['timestamp_ms'] in closed_lo_candles_cache:
                                    expected = {
                                        'open' : closed_lo_candles_cache[closed_candle['timestamp_ms']]['open'],
                                        'high' : closed_lo_candles_cache[closed_candle['timestamp_ms']]['high'],
                                        'low' : closed_lo_candles_cache[closed_candle['timestamp_ms']]['low'],
                                        'close' : closed_lo_candles_cache[closed_candle['timestamp_ms']]['close'],
                                        'volume' : closed_lo_candles_cache[closed_candle['timestamp_ms']]['volume'],
                                    }
                                    actual = {
                                        'open' : closed_candle['open'],
                                        'high' : closed_candle['high'],
                                        'low' : closed_candle['low'],
                                        'close' : closed_candle['close'],
                                        'volume' : closed_candle['volume'],
                                    }
                                    if (
                                        expected['open']!=actual['open']
                                        or expected['high']!=actual['high']
                                        or expected['low']!=actual['low']
                                        or expected['close']!=actual['close']
                                        or expected['volume']!=actual['volume']
                                    ):
                                        logger.error(f"#closed_candle_mutation in pd_lo_candles_w_ta: {closed_candle['datetime']} ({closed_candle['timestamp_ms']})")
                                        prettyprint = pformat(expected, indent=2, width=100)
                                        logger.error(f"expected: {prettyprint}")
                                        prettyprint = pformat(actual, indent=2, width=100)
                                        logger.error(f"actual: {prettyprint}")

                                        closed_lo_candles_cache[closed_candle['timestamp_ms']] = closed_candle

                                if closed_trailing_candles:
                                    oldest_kept_ts = closed_trailing_candles[0]['timestamp_ms']
                                    for ts in [t for t in closed_lo_candles_cache if t < oldest_kept_ts]:
                                        del closed_lo_candles_cache[ts]
                        
                        trailing_candles = _trailing_candles.values.tolist()                                
                        trailing_candles = [dict(zip(pd_lo_candles_w_ta.columns, row)) for row in pd_lo_candles_w_ta.tail(param['reversal_num_intervals']+1).values.tolist()]

                        logger.info(f"#lo_trailing_candles")
                        for trailing_candle in trailing_candles:
                            logger.info(f"{trailing_candle['datetime']} ({trailing_candle['timestamp_ms']}) open: {trailing_candle['open']}, high: {trailing_candle['high']}, low: {trailing_candle['low']}, close: {trailing_candle['close']}, volume: {trailing_candle['volume']}")
                        
                    else:
                        lo_candles_invalid_reason = f"stale candles. candles_age: {candles_age}, lo_interval_ms: {lo_interval_ms}, timestamp_ms: {lo_row['timestamp_ms']}"
                        
                        lo_candles_valid = False
                        err_msg = {
                            'current_ts_ms' : int(dt_now.timestamp() *1000),
                            'lo_row_timestamp_ms' : int(lo_row['timestamp_ms']),
                            'candles_age' : int(candles_age),
                            'lo_interval_ms' : int(lo_interval_ms)
                        }
                        log(err_msg, LogLevel.CRITICAL)
                        # dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} Invalid lo_candles", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)
                else:
                    lo_candles_invalid_reason = f"missing lo candles."

                    lo_candles_valid = False
                    err_msg = f"lo candles missing, topic: {lo_candles_w_ta_topic}"
                    log(err_msg, LogLevel.CRITICAL)
                    if loop_counter>100: # Don't send alerts during startups
                        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} Invalid lo_candles", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                if orderbook_topic in keys:
                    message = redis_client.get(orderbook_topic)
                    if message:
                        message = message.decode('utf-8')
                    ob = json.loads(message) if message else None

                    orderbook_valid = ob['is_valid']
                    validation_reason = ob['reason']

                    ob_age_sec = (datetime.now().timestamp()-ob['timestamp'])
                    if ob_age_sec > param['ob_max_age_sec']:
                        orderbook_valid = False
                        validation_reason = f"stale orderbook, ob_age_sec: {ob_age_sec}"

                    if not orderbook_valid:
                        err_msg = f"Invalid orderbook, topic: {orderbook_topic}, reason: {validation_reason}. Fetch from REST instead"
                        log(err_msg, LogLevel.WARNING)

                else:
                    orderbook_valid = False
                    err_msg = f"orderbook missing from message bus, topic: {orderbook_topic}, fetch from REST instead"
                    log(err_msg, LogLevel.WARNING)
                    
                if not orderbook_valid:
                    ob = await exchange.fetch_order_book(symbol=_ticker, limit=10) 
                    if 'timestamp' not in ob:
                        ob['timestamp'] = time.time() *1000

                if (
                    param['build_volume_profile']
                    and (loop_counter%100==0) # VAH/L and PoC don't need updated too freq, recalc only every hundred iterations is fine
                ):
                    hi_volume_profile = compute_volume_profile(
                        pd_candles = pd_hi_candles_w_ta,
                        level_granularity = 0.1, # i.e. 10%
                        ohlc = 'close' # Compute volume profile from 'close' prices? Permissible values: open, high, low, close
                    )

                    lo_volume_profile = compute_volume_profile(
                        pd_candles = pd_lo_candles_w_ta,
                        level_granularity = 0.1, # i.e. 10%
                        ohlc = 'close' # Compute volume profile from 'close' prices? Permissible values: open, high, low, close
                    )

                    log("#poc")
                    for x in hi_volume_profile:
                        bucket_key = x['bucket_key']
                        volume = x['volume']
                        local_maxima = x['local_maxima']
                        if local_maxima:
                            point_of_control = f'hi_volume_profile, {bucket_key} volume: {int(volume):,}'
                            log(point_of_control)

                    for x in lo_volume_profile:
                        bucket_key = x['bucket_key']
                        volume = x['volume']
                        local_maxima = x['local_maxima']
                        if local_maxima:
                            point_of_control = f'lo_volume_profile, {bucket_key} volume: {int(volume):,}'
                            log(point_of_control)

                ob_features : OrderBookFeatures = extract_ob_features(
                    ob=ob,
                    order_notional=param['amount_quote_ccy'],
                    price_level_separation_bps=level_granularity if level_granularity and level_granularity>0 else 10,
                    atr_bps=hi_row_tm1['atr_bps'],
                    focus_atr_multiple=int(algo_param['tp_max_percent']*1000/hi_row_tm1['atr_bps']) if algo_param['tp_max_percent'] and algo_param['tp_max_percent']!=-1 else 10,
                    wall_threshold_multiplier=None # If set to None, skip compute buy/sell walls
                )
                spread_bps : float = ob_features['best_spread_bps']
                best_bid : float = ob_features['best_bid']
                best_ask : float = ob_features['best_ask']
                mid : float = ob_features['mid']
                spread_bps_by_order_notional : float = ob_features['spread_bps_by_order_notional']

                ob_features : OrderBookFeatures = extract_ob_features(
                    ob=ob,
                    order_notional=100_000,
                    price_level_separation_bps=level_granularity if level_granularity and level_granularity>0 else 10,
                    atr_bps=hi_row_tm1['atr_bps'],
                    focus_atr_multiple=int(algo_param['tp_max_percent']*1000/hi_row_tm1['atr_bps']) if algo_param['tp_max_percent'] and algo_param['tp_max_percent']!=-1 else 10,
                    wall_threshold_multiplier=None # If set to None, skip compute buy/sell walls
                )
                spread_bps_by_order_100k_notional : float = ob_features['spread_bps_by_order_notional']

                # amount_quote_ccy takes precedence over amount_base_ccy
                if param['amount_quote_ccy']:
                    param['amount_base_ccy'] = round_to_sigfigs(param['amount_quote_ccy']/mid, sigfigs=6)
                    param['max_pos_amount_base_ccy'] = round_to_sigfigs(param['max_pos_amount_quote_ccy']/mid, sigfigs=6)
                log(f"Sizing info, mid: {mid}, amount_quote_ccy: {param['amount_quote_ccy']}, amount_base_ccy: {param['amount_base_ccy']}, max_pos_amount_quote_ccy: {param['max_pos_amount_quote_ccy']}, max_pos_amount_base_ccy: {param['max_pos_amount_base_ccy']}")
                
                msd_adj = param['price_levels_msd_adj'] if 'price_levels_msd_adj' in param else 0
                adjacent_levels = compute_adjacent_levels(num=mid, level_granularity=level_granularity, msd_adj=msd_adj, num_levels_per_side=2)
                level_below = round_to_sigfigs(adjacent_levels[1], sigfigs=6)
                level_above = round_to_sigfigs(adjacent_levels[2], sigfigs=6)
                if level_granularity==0:
                    idx_level_below, idx_level_above = 0, 1
                    for level in adjacent_levels:
                        level_below = adjacent_levels[idx_level_below]
                        if level_below>mid:
                            idx_level_below = idx_level_below - 1
                            level_below = adjacent_levels[idx_level_below]
                            break
                        else:
                            idx_level_below += 1
                    idx_level_above = idx_level_below +1
                    level_above = adjacent_levels[idx_level_above]

                pd_position_cache.loc[position_cache_row.name, 'ob_mid'] = mid
                pd_position_cache.loc[position_cache_row.name, 'spread_bps'] = spread_bps
                pd_position_cache.loc[position_cache_row.name, 'spread_bps_by_order_notional'] = spread_bps_by_order_notional
                pd_position_cache.loc[position_cache_row.name, 'spread_bps_by_order_100k_notional'] = spread_bps_by_order_100k_notional
                pd_position_cache.loc[position_cache_row.name, 'ob_best_bid'] = best_bid
                pd_position_cache.loc[position_cache_row.name, 'ob_best_ask'] = best_ask
                pd_position_cache.loc[position_cache_row.name, 'level_granularity'] = param['level_granularity']
                pd_position_cache.loc[position_cache_row.name, 'level_below'] = level_below
                pd_position_cache.loc[position_cache_row.name, 'level_above'] = level_above

                position_summary : Dict[str, Union[str, int, float]] = {
                            'key' : f"{gateway_id} {_ticker}",
                            'gateway_id' : gateway_id,
                            'ticker' : _ticker,
        
                            'pos' : round(float(pos), 4) if pos else "---",
                            'pos_usdt' : round(float(pos_usdt), 4) if pos_usdt else "---",
                            'pos_side' : pos_side.name,
                            'pos_status' : pos_status,
                            'block_entries' : block_entries,
                            'pos_created' : pos_created.strftime("%Y%m%d %H-%M-%S") if pos_created else "---",
                            'pos_closed' : pos_closed.strftime("%Y%m%d %H-%M-%S") if pos_closed else "---",
        
                            'pnl_live_bps' : float(pnl_live_bps) if pnl_live_bps else "---",
                            'pos_tp_min_crossed' : pos_tp_min_crossed.strftime("%Y%m%d %H-%M-%S") if pos_tp_min_crossed else "---",
        
                            'tp_min_percent' : float(tp_min_percent) if tp_min_percent else "---",
                            'tp_max_percent' : float(tp_max_percent) if tp_max_percent else "---",
                            'sl_hard_percent' : float(sl_hard_percent) if sl_hard_percent else "---",
                            'running_sl_percent_hard' : float(running_sl_percent_hard) if running_sl_percent_hard else "---",
                            
                            'sl_trailing_min_threshold_crossed' : bool(sl_trailing_min_threshold_crossed),
                            'mid' : mid,
                            'entry_px' : float(entry_px) if entry_px else "---",
                            'close_px' : float(close_px) if close_px else "---",
                            'tp_max_target' : float(tp_max_target) if tp_max_target else "---",
                            'tp_min_target' : float(tp_min_target) if tp_min_target else "---",
                            'sl_price' : float(sl_price) if sl_price else "---",
                            'max_pnl_potential_bps' : float(max_pnl_potential_bps) if max_pnl_potential_bps else "---",
        
                            'unreal_live' : float(unreal_live) if unreal_live else "---",
                            'max_unreal_live' : float(max_unreal_live) if max_unreal_live else "---",
                            'max_pain' : float(max_pain) if max_pain else "---",
                            'max_recovered_pnl' : float(max_recovered_pnl) if max_recovered_pnl else "---",
                            'pnl_live_bps' : float(pnl_live_bps) if pnl_live_bps else "---",
                            'pnl_open_bps' : float(pnl_open_bps) if pnl_open_bps else "---",
                            'max_unreal_live_bps' : float(max_unreal_live_bps) if max_unreal_live_bps else "---",
                            'max_unreal_open_bps' : float(max_unreal_open_bps) if max_unreal_open_bps else "---",
                            'max_pain_percent_notional' : float(max_pain_percent_notional) if max_pain_percent_notional else "---",
                            'max_recovered_pnl_percent_notional' : float(max_recovered_pnl_percent_notional) if max_recovered_pnl_percent_notional else "---",
        
                            'block_entry_reason' : block_entry_reason if block_entry_reason else "---", # Lengthy, leave it to last
                            'command_trigger_update' : command_trigger_update # Indicates to strategy_master if this update is a command triggered adhoc update.
                        }

                if pos!=0 and pos_status==PositionStatus.OPEN.name: # PNL EVALUATION block. Note checking pos_status, in additional to pos, is important: pos can have residuals when the position practically closed.
                    pos_usdt = round_to_sigfigs(mid * pos, sigfigs=6)
                    pd_position_cache.loc[position_cache_row.name, 'pos_usdt'] = pos_usdt

                    if pos_side == OrderSide.BUY:
                        unreal_live = round_to_sigfigs((mid - entry_px) * pos, sigfigs=6)
                        unrealized_pnl_optimistic, unrealized_pnl_pessimistic = unreal_live, unreal_live

                        if lo_candles_valid:
                            # Why max/min? trailing_candles[-1] from candles_provider fresh enough? 
                            unrealized_pnl_optimistic = round_to_sigfigs((max(mid, trailing_candles[-1]['high']) - entry_px) * pos, sigfigs=6)
                            unrealized_pnl_pessimistic = round_to_sigfigs((min(mid, trailing_candles[-1]['low']) - entry_px) * pos, sigfigs=6)
                        unrealized_pnl_open = unreal_live
                        if total_sec_since_pos_created > (lo_interval_ms/1000) and lo_candles_valid:
                            '''
                            "unrealized_pnl_open": To align with backtests, motivation is to avoid spikes and trigger trailing stops too early.
                            But we need be careful with tall candles immediately upon entries.
                                trailing_candles[-1] is latest candle
                            Example long BTC, a mean reversion trade
                                entry_px        $97,000
                                open            $99,000 (This is trailing_candles[-1][1], so it's big red candle)
                                mid             $97,200 (Seconds after entry)

                                unreal_live                 $200 per BTC
                                unrealized_pnl_open $2000 per BTC (This is very misleading! This would cause algo to TP prematurely!)
                            Thus for new entries, 
                                unrealized_pnl_open = unreal_live
                            This here, deviates from backtest_core.
                            '''
                            unrealized_pnl_open = (trailing_candles[-1]['open'] - entry_px) * pos
                    elif pos_side == OrderSide.SELL:
                        unreal_live = round_to_sigfigs((entry_px - mid) * abs(pos), sigfigs=6)
                        unrealized_pnl_optimistic, unrealized_pnl_pessimistic = unreal_live, unreal_live
                        
                        if lo_candles_valid:
                            # Why max/min? trailing_candles[-1] from candles_provider fresh enough? 
                            unrealized_pnl_optimistic = round_to_sigfigs((entry_px - min(mid, trailing_candles[-1]['low'])) * abs(pos), sigfigs=6)
                            unrealized_pnl_pessimistic = round_to_sigfigs((entry_px - max(mid, trailing_candles[-1]['high'])) * abs(pos), sigfigs=6)
                        unrealized_pnl_open = unreal_live
                        if total_sec_since_pos_created > lo_interval_ms/1000 and lo_candles_valid:
                            unrealized_pnl_open = (entry_px - trailing_candles[-1]['open']) * abs(pos)

                    if lo_candles_valid:
                        # lamda's may reference candles
                        if this_ticker_open_trades:
                            '''
                            We're only re-evaluating sl_adj here, but NOT trailing_stop_threshold_eval.
                                a) allow_entry_final decides target_price and it may not respect tp_max_percent, or ratio tp_minmax_ratio (i.e. tp_min_percent/tp_max_percent)
                                   max_pnl_potential_bps may not equal tp_max_percent!
                                b) trailing stop is evaluated using calc_eff_trailing_sl, which depends only on tp_min_percent and tp_max_percent. Not target_price!
                                   For session specific logic in trailing_stop_threshold_eval, they should be set upon ENTRY, not here.
                            '''
                            kwargs = {k: v for k, v in locals().items() if k in sl_adj_func_params}
                            sl_adj_func_result = sl_adj_func(**kwargs)
                            running_sl_percent_hard = round(sl_adj_func_result['running_sl_percent_hard'], 2)

                        if pos_side == OrderSide.BUY:
                            sl_price = round_to_sigfigs(entry_px * (1 - running_sl_percent_hard/100), sigfigs=6)
                        elif pos_side == OrderSide.SELL:
                            sl_price = round_to_sigfigs(entry_px * (1 + running_sl_percent_hard/100), sigfigs=6)

                        # Don't update tp_max_price, allow_entry_final decides target_price on ENTRY. target_price may be used in tp_eval as final TP threshold. 
                        # Trailing stop uses calc_eff_trailing_sl, it depends on tp_min_percent and tp_max_percent only.
                        pd_position_cache.loc[position_cache_row.name, 'sl_price'] = sl_price

                    else:
                        # Fallback
                        # For 'running_sl_percent_hard', simply skip updating until you have candles again.

                        # sl_adj_func may use candles, so fall back mechanism is simply not further update 'running_sl_percent_hard'
                        # Given sl_adj_func generally only tighten stops as your trade goes greener greener, cap it by param['sl_hard_percent'] just in case.
                        if param['sl_hard_percent']!=-1:
                            running_sl_percent_hard = min(running_sl_percent_hard, param['sl_hard_percent']) 

                    pnl_live_bps = round(unreal_live / abs(pos_usdt) * 10000, 2) if pos_usdt else 0
                    pnl_open_bps = round(unrealized_pnl_open / abs(pos_usdt)  * 10000, 2) if pos_usdt else 0
                    unrealized_pnl_optimistic_bps = round(unrealized_pnl_optimistic / abs(pos_usdt)  * 10000, 2) if pos_usdt else 0

                    if param['tp_min_threshold_mode']=="open":
                        pnl_percent_notional = pnl_open_bps/100 # pnl_percent_notional evaluated using pnl_open_bps to avoid spikes
                    elif param['tp_min_threshold_mode']=="live":
                        pnl_percent_notional = pnl_live_bps/100

                    if unreal_live>max_unreal_live:
                        max_unreal_live = unreal_live
                    if unrealized_pnl_optimistic>max_unreal_live:
                        max_unreal_live = unrealized_pnl_optimistic

                    if pnl_live_bps>max_unreal_live_bps:
                        max_unreal_live_bps = pnl_live_bps
                    if (
                        unrealized_pnl_optimistic_bps>max_unreal_live_bps
                        and total_sec_since_pos_created > lo_interval_ms/1000 # max_unreal_live_bps evaluated using unrealized_pnl_optimistic_bps? This should NOT include using ENTRY candle, as that'd include price history prior to entry!
                        and lo_candles_valid
                    ):
                        max_unreal_live_bps = unrealized_pnl_optimistic_bps                               

                    if pnl_open_bps>max_unreal_open_bps:
                        max_unreal_open_bps = pnl_open_bps

                    if unrealized_pnl_pessimistic < max_pain:
                        max_pain = unrealized_pnl_pessimistic

                    if unrealized_pnl_optimistic < 0 and unrealized_pnl_optimistic>max_pain:
                        recovered_pnl = unrealized_pnl_optimistic - max_pain
                        if recovered_pnl > max_recovered_pnl:
                            max_recovered_pnl = recovered_pnl

                    max_pain_percent_notional = round(max_pain / pos_usdt * 100, 2)
                    max_recovered_pnl_percent_notional = round(max_recovered_pnl / pos_usdt * 100, 2)

                    loss_trailing = round((1 - pnl_live_bps/max_unreal_live_bps) * 100, 2) if pnl_live_bps>0 else 0

                    pd_position_cache.loc[position_cache_row.name, 'unreal_live'] = unreal_live
                    pd_position_cache.loc[position_cache_row.name, 'max_unreal_live'] = max_unreal_live
                    pd_position_cache.loc[position_cache_row.name, 'max_pain'] = max_pain
                    pd_position_cache.loc[position_cache_row.name, 'max_recovered_pnl'] = max_recovered_pnl
                    pd_position_cache.loc[position_cache_row.name, 'pnl_live_bps'] = pnl_live_bps
                    pd_position_cache.loc[position_cache_row.name, 'pnl_open_bps'] = pnl_open_bps
                    pd_position_cache.loc[position_cache_row.name, 'max_unreal_live_bps'] = max_unreal_live_bps
                    pd_position_cache.loc[position_cache_row.name, 'max_unreal_open_bps'] = max_unreal_open_bps

                    pd_position_cache.loc[position_cache_row.name, 'loss_trailing'] = loss_trailing
                    pd_position_cache.loc[position_cache_row.name, 'running_sl_percent_hard'] = running_sl_percent_hard

                    if not this_ticker_open_trades:
                        # Strategy lambdas may reference 'this_ticker_open_trades'. 
                        # Also, appending here, again, why? this_ticker_open_trades would have been cleared on restarts. This is to restore the collection from position cache. Bear in mind, however, for multi-slice entries, entries are flattened into one single trade.
                        this_ticker_open_trades.append(
                            {
                                'entry_timestamp_ms' : int(pos_created.timestamp()),
                                'ticker' : _ticker,
                                'side' : pos_side.name.lower(), # backtests uses lower case
                                'amount' : pos_usdt,
                                'entry_price' : entry_px,
                                'target_price' : tp_max_target
                            }
                        )

                    log(f"pnl_eval_block unreal_live: {round(unreal_live, 2)}, pnl_live_bps: {pnl_live_bps}, pnl_open_bps: {pnl_open_bps}, tp_min_percent: {tp_min_percent}, tp_max_percent: {tp_max_percent}, sl_percent_trailing: {param['sl_percent_trailing']}, max_unreal_live_bps: {max_unreal_live_bps}, max_unreal_open_bps: {max_unreal_open_bps}, effective_tp_trailing_percent: {effective_tp_trailing_percent}, loss_trailing: {loss_trailing}, running_sl_percent_hard: {running_sl_percent_hard}")
                    
                '''
                On turn of interval, candles_provider may need a little time to publish latest candles.
                It's by design strategy_executor will make entries only if you have valid candles.
                However, TP/SL may be triggered regardless - mid price is coming from orderbook, not historical candles.
                '''
                hi_candles_valid_check = f"hi_candles_w_ta_topic: {hi_candles_w_ta_topic}, hi_candles_valid: {hi_candles_valid}, hi_candles_invalid_reason: {hi_candles_invalid_reason}"
                lo_candles_valid_check = f"lo_candles_w_ta_topic: {lo_candles_w_ta_topic}, lo_candles_valid: {lo_candles_valid}, lo_candles_invalid_reason: {lo_candles_invalid_reason}"
                if hi_candles_valid and lo_candles_valid:
                    print(hi_candles_valid_check)
                    print(lo_candles_valid_check)
                else:
                    log(hi_candles_valid_check, log_level=LogLevel.ERROR)
                    log(lo_candles_valid_check, log_level=LogLevel.ERROR)

                if hi_candles_valid and lo_candles_valid:
                    if param['dump_candles']:
                        pd_hi_candles_w_ta.to_csv(f"hi_candles_{_ticker.replace(':','').replace('/','')}.csv")
                        pd_lo_candles_w_ta.to_csv(f"lo_candles_{_ticker.replace(':','').replace('/','')}.csv")
                        
                    preentry_updates = TargetStrategy.stage_strat_specific_preentry_data(
                        algo_param = algo_param,
                        pd_hi_candles_w_ta = pd_hi_candles_w_ta,
                        pd_lo_candles_w_ta = pd_lo_candles_w_ta,
                        ob = ob,

                        mid = mid,
                        best_ask = best_ask,
                        best_bid = best_bid,
                        lo_row_tm1 = lo_row_tm1,

                        dt_targettz = dt_targettz,

                        this_ticker_open_trades = this_ticker_open_trades,
                        
                        strategy_specific_data_cache = strategy_specific_data_cache,

                        exchange = exchange
                    )
                    if preentry_updates:
                        prettyprint = pformat(preentry_updates, indent=2, width=100)
                        log(prettyprint, LogLevel.CRITICAL)
                        dispatch_notification(title=f"#preentry_cache_updates {param['current_filename']} {param['gateway_id']} {_ticker}", message=preentry_updates, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                    # Strategies uses different indicators, thus: TargetStrategy.get_strategy_indicators()
                    _all_indicators = {}

                    pd_position_cache.loc[position_cache_row.name, "lo_row_tm1:datetime"] = lo_row_tm1['datetime']
                    pd_position_cache.loc[position_cache_row.name, "lo_row:datetime"] = lo_row['datetime']
                    pd_position_cache.loc[position_cache_row.name, "hi_row:datetime"] = hi_row['datetime']
                    pd_position_cache.loc[position_cache_row.name, "lo_row:timestamp_ms"] = str(lo_row['timestamp_ms']) # For display purpose, cast to str so won't print scientific notation
                    pd_position_cache.loc[position_cache_row.name, "hi_row:timestamp_ms"] = str(hi_row['timestamp_ms'])
                    pd_position_cache.loc[position_cache_row.name, "lo_row_tm1:id"] = lo_row_tm1.name
                    pd_position_cache.loc[position_cache_row.name, "hi_row_tm1:id"] = hi_row_tm1.name

                    _all_indicators["lo_row_tm1:datetime"] = lo_row_tm1['datetime'].strftime("%Y-%m-%d %H:%M")
                    _all_indicators["lo_row:datetime"] = lo_row['datetime'].strftime("%Y-%m-%d %H:%M")
                    _all_indicators["hi_row:datetime"] = hi_row['datetime'].strftime("%Y-%m-%d %H:%M")
                    _all_indicators["lo_row:timestamp_ms"] = int(lo_row['timestamp_ms'])
                    _all_indicators["hi_row:timestamp_ms"] = int(hi_row['timestamp_ms'])
                    _all_indicators["lo_row_tm1:id"] = lo_row_tm1.name
                    _all_indicators["hi_row_tm1:id"] = hi_row_tm1.name
                    _all_indicators['level_below'] = level_below
                    _all_indicators['level_above'] = level_above

                    for indicator in strategy_indicators:
                        indicator_source : str = indicator.split(":")[0]
                        indicator_name = indicator.split(":")[-1]
                        if indicator_source=="lo_row":
                            indicator_value = lo_row[indicator_name] if indicator_name in pd_lo_candles_w_ta.columns else None
                        elif indicator_source=="lo_row_tm1":
                            indicator_value = lo_row_tm1[indicator_name] if indicator_name in pd_lo_candles_w_ta.columns else None
                        elif indicator_source=="hi_row":
                            indicator_value = hi_row[indicator_name] if indicator_name in pd_hi_candles_w_ta.columns else None
                        elif indicator_source=="hi_row_tm1":
                            indicator_value = hi_row_tm1[indicator_name] if indicator_name in pd_hi_candles_w_ta.columns else None
                        elif indicator_source=="strategy_specific_data_cache":
                            indicator_value = strategy_specific_data_cache[indicator_name] if indicator_name in strategy_specific_data_cache else None
                        pd_position_cache.loc[position_cache_row.name, indicator] = indicator_value
                        _all_indicators[indicator] = indicator_value
                    
                    last_candles=trailing_candles # aliases

                    if not pos or pos==0: # @todo: align with backtest_core, allow multi-slices entries
                        start_allow_entry_initial = time.time()
                        kwargs = {k: v for k, v in locals().items() if k in allow_entry_initial_func_params}
                        allow_entry_func_initial_result = allow_entry_initial_func(**kwargs)
                        allow_entry_initial_long = allow_entry_func_initial_result['long']
                        allow_entry_initial_short = allow_entry_func_initial_result['short']
                        elapsed_ms_allow_entry_initial = int((time.time() - start_allow_entry_initial) *1000)

                        log(f"block_entries: {block_entries}, allow_entry_initial_long: {allow_entry_initial_long}, allow_entry_initial_short: {allow_entry_initial_short}, elapsed_ms_allow_entry_initial: {elapsed_ms_allow_entry_initial}")

                        assert(not(allow_entry_initial_long and allow_entry_initial_short))
                        
                        allow_entry = (
                            (allow_entry_initial_long and param['long_short'] in [ 'long_short', 'long_only' ])
                            or (allow_entry_initial_short and param['long_short'] in [ 'long_short', 'short_only' ])
                        )
                        allow_entry = allow_entry and pos_status!=PositionStatus.OPEN.name
                        if allow_entry and not block_entries:
                            kwargs = {k: v for k, v in locals().items() if k in allow_entry_final_func_params}
                            allow_entry_func_final_result = allow_entry_final_func(**kwargs)
                            allow_entry_final_long = allow_entry_func_final_result['long']
                            allow_entry_final_short = allow_entry_func_final_result['short']

                            target_price, target_price_long, target_price_short = None, None, None
                            if allow_entry_final_long and allow_entry_func_final_result['target_price_long']:
                                target_price_long = round_to_sigfigs(allow_entry_func_final_result['target_price_long'], sigfigs=6)
                                if allow_entry_initial_long:
                                    target_price = target_price_long
                            if allow_entry_final_short and allow_entry_func_final_result['target_price_short']:
                                target_price_short = round_to_sigfigs(allow_entry_func_final_result['target_price_short'], sigfigs=6)
                                if allow_entry_initial_short:
                                    target_price = target_price_short

                            log(f"allow_entry_final_long: {allow_entry_final_long}, target_price_long: {target_price_long}, allow_entry_final_short: {allow_entry_final_short}, target_price_short: {target_price_short}")

                            allow_entry_final_long = allow_entry_initial_long and allow_entry_final_long and (
                                (pos==0 and pos_status in [ PositionStatus.UNDEFINED.name, PositionStatus.CLOSED.name, PositionStatus.SL.name ])
                                or (pos>0 and pos + param["amount_base_ccy"] <= param['max_pos_amount_base_ccy'])
                            )
                            allow_entry_final_short = allow_entry_initial_short and allow_entry_final_short and (
                                (pos==0 and pos_status in [ PositionStatus.UNDEFINED.name, PositionStatus.CLOSED.name, PositionStatus.SL.name ])
                                or (pos<0 and abs(pos) + param["amount_base_ccy"] <= param['max_pos_amount_base_ccy'])
                            )
                            
                            assert(not(allow_entry_final_long and allow_entry_final_short))

                            pnl_potential_bps : Union[float, None] = None
                            if allow_entry_final_long or allow_entry_final_short:
                                if allow_entry_final_long:
                                    side = 'buy'
                                    if target_price_long:
                                        pnl_potential_bps = (target_price_long/mid - 1) *10000 if target_price_long else None
                                elif allow_entry_final_short:
                                    side = 'sell'
                                    if target_price_short:
                                        pnl_potential_bps = (mid/target_price_short - 1) *10000 if target_price_short else None
                                else:
                                    raise ValueError("Either allow_long or allow_short!")

                                if pnl_potential_bps:
                                    pnl_potential_bps = round(pnl_potential_bps, 2)

                                '''
                                tp_min_percent adj: Strategies where target_price not based on tp_max_percent, but variable
                                Also be careful, not all strategies set target price so max_pnl_potential_bps can be null!
                                '''
                                kwargs = {k: v for k, v in locals().items() if k in trailing_stop_threshold_eval_func_params}
                                trailing_stop_threshold_eval_func_result = trailing_stop_threshold_eval_func(**kwargs)
                                tp_min_percent = trailing_stop_threshold_eval_func_result['tp_min_percent']
                                tp_max_percent = trailing_stop_threshold_eval_func_result['tp_max_percent']
                                
                                tp_minmax_ratio = tp_min_percent/tp_max_percent
                                if pnl_potential_bps and pnl_potential_bps<tp_max_percent:
                                    _tp_max_percent = pnl_potential_bps/100
                                    _tp_min_percent = tp_minmax_ratio * tp_max_percent
                                    log(f"pnl_potential_bps {int(pnl_potential_bps)} is less than tp_max_percent? Check allow_entry_final target_price calc vs logic in trailing_stop_threshold_eval. Adjusting tp_max_percent from {tp_max_percent} to {_tp_max_percent}. tp_min_percent from {tp_min_percent} to {_tp_min_percent}.")
                                    tp_max_percent = _tp_max_percent
                                    tp_min_percent = _tp_min_percent

                                # log(f"param tp_max_percent: {param['tp_max_percent']}, param tp_min_percent: {param['tp_min_percent']}, tp_minmax_ratio: {tp_minmax_ratio}, pnl_potential_bps: {pnl_potential_bps}, effective tp_max_percent: {tp_max_percent}, effective tp_min_percent: {tp_min_percent}")
                                
                                kwargs = {k: v for k, v in locals().items() if k in order_notional_adj_func_params}
                                order_notional_adj_func_result = order_notional_adj_func(**kwargs)
                                target_order_notional = order_notional_adj_func_result['target_order_notional']
                                
                                log(f"******** ENTRY (loop# {loop_counter}) ********")
                                entry_start_timestamp = datetime.now().timestamp()
                                entry_positions : List[DivisiblePosition] = [
                                    DivisiblePosition(
                                        ticker = _ticker,
                                        side = side,
                                        amount = target_order_notional,
                                        leg_room_bps = param['leg_room_bps'],
                                        order_type = param['order_type'],
                                        slices = param['slices'],
                                        wait_fill_threshold_ms = param['wait_fill_threshold_ms'],
                                        ref_price = mid,
                                        max_slippage_from_ref_price_bps = tp_min_percent * 100 * (param['max_slippage_percent_tp_min']/100) if 'max_slippage_percent_tp_min' in param and param['max_slippage_percent_tp_min'] else None,
                                        fees_ccy=param['fees_ccy'],
                                        expected_pos_after_execution=(pos + target_order_notional)
                                    )
                                ]
                                log(f"dispatching {side} orders to {gateway_id}")
                                executed_positions : Union[Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES], None] = execute_positions(
                                                                                                                redis_client=redis_client,
                                                                                                                positions=entry_positions,
                                                                                                                ordergateway_pending_orders_topic=ordergateway_pending_orders_topic,
                                                                                                                ordergateway_executions_topic=ordergateway_executions_topic
                                                                                                                )
                                for executed_position in executed_positions:
                                    if not executed_position['done']:
                                        err_msg = executed_position['execution_err']
                                        log(err_msg, log_level=LogLevel.ERROR)
                                        dispatch_notification(
                                            title=f"singlelegta error from order gateway {gateway_id}!!", 
                                            message=err_msg, 
                                            footer=param['notification']['footer'], 
                                            params=notification_params, 
                                            log_level=logging.ERROR)
                                        raise ValueError(err_msg)
                                executed_position = executed_positions[0] # We sent only one DivisiblePosition.
                                
                                new_pos_from_exchange = executed_position['filled_amount']
                                amount_filled_usdt = round_to_sigfigs(mid * new_pos_from_exchange, sigfigs=6)
                                entry_px = executed_position['average_cost']
                                new_pos_usdt_from_exchange = new_pos_from_exchange * executed_position['average_cost']
                                fees = executed_position['fees']

                                # To make it more bullet proof: For whatever reason average_cost is zero?
                                slippage_bps = round( (max(entry_px, mid)/min(entry_px, mid) -1) * 10000, 2) if entry_px!=0 else None

                                done_timestamp_ms = executed_position['done_timestamp_ms']
                                entry_duration_ms = round(( (done_timestamp_ms/1000) - entry_start_timestamp ) *1000, 3)
                                            
                                # Strategy lambdas may reference 'this_ticker_open_trades'. Also depending on implementation, 'this_ticker_open_trades' may be referenced from other lambdas, so add upon entries. 
                                new_open_trade = {
                                        'entry_timestamp_ms' : done_timestamp_ms,
                                        'ticker' : _ticker,
                                        'side' : side,
                                        'amount' : amount_filled_usdt,
                                        'entry_price' : entry_px,
                                        'target_price' : target_price
                                    }
                                
                                # Some strategies have sl_adj logic which works in conjunction with order_notional_adj, if you want sl_price in notification correct, you need trigger sl_adj before notification dispatched. 
                                kwargs = {k: v for k, v in locals().items() if k in sl_adj_func_params}
                                sl_adj_func_result = sl_adj_func(**kwargs)
                                running_sl_percent_hard = round(sl_adj_func_result['running_sl_percent_hard'], 2)

                                assert(running_sl_percent_hard>0)
                                
                                '''
                                recalculate targets, based on entry_px.
                                    a) allow_entry_final decides target_price and it may not respect tp_max_percent, or ratio tp_minmax_ratio (i.e. tp_min_percent/tp_max_percent)
                                       As a result, pnl_potential_bps may not equal tp_max_percent!
                                    b) trailing stop is evaluated using calc_eff_trailing_sl, which depends only on tp_min_percent and tp_max_percent. Not target_price!
                                       For session specific logic in trailing_stop_threshold_eval, they should be set upon ENTRY.
                                    c) tp_eval, and default implementation of backtest_core generic_tp_eval, may rely on target_price, not percentages. 
                                Design decision is tp_max_price set to target_price from allow_entry_final, rather than based on tp_max_percent or tp_minmax_ratio.
                                '''
                                if side=='buy':
                                    tp_max_price = round_to_sigfigs(
                                        target_price if target_price else entry_px * (1 + tp_max_percent/100), # Not all strategies allow_entry_func_final return target_price
                                        sigfigs=6
                                    )
                                    tp_min_price = round_to_sigfigs(entry_px * (1 + tp_min_percent/100), sigfigs=6)
                                    sl_price = round_to_sigfigs(entry_px * (1 - running_sl_percent_hard/100), sigfigs=6)

                                    # negative slippage is to your favor
                                    slippage_bps = (-1 * slippage_bps) if slippage_bps and entry_px<mid else slippage_bps

                                elif side=='sell':
                                    tp_max_price = round_to_sigfigs(
                                        target_price if target_price else entry_px * (1 - tp_max_percent/100), # Not all strategies allow_entry_func_final return target_price
                                        sigfigs=6
                                    )
                                    tp_min_price = round_to_sigfigs(entry_px * (1 - tp_min_percent/100), sigfigs=6)
                                    sl_price = round_to_sigfigs(entry_px * (1 + running_sl_percent_hard/100), sigfigs=6)

                                    # negative slippage is to your favor
                                    slippage_bps = (-1 * slippage_bps) if slippage_bps and entry_px>mid else slippage_bps

                                new_open_trade['target_price'] = tp_max_price
                                this_ticker_open_trades.append(new_open_trade)
                                if side == 'buy':
                                    assert(new_open_trade['target_price']>new_open_trade['entry_price'])
                                if side == 'sell':
                                    assert(new_open_trade['target_price']<new_open_trade['entry_price'])

                                tp_max_pnl_est = abs(amount_filled_usdt) * tp_max_percent/100
                                tp_min_pnl_est = abs(amount_filled_usdt) * tp_min_percent/100
                                sl_pnl_est = abs(amount_filled_usdt) * running_sl_percent_hard/100

                                executed_position['position'] = {
                                        'loop_counter' : loop_counter,
                                        'status' : 'open',
                                        'entry_px' : entry_px,
                                        'mid' : mid,
                                        'slippage_bps' : slippage_bps,
                                        'amount_base_ccy' : executed_position['filled_amount'] if not param['privacy_first'] else "---",
                                        'tp_min_price' : tp_min_price,
                                        'tp_max_price' : tp_max_price,
                                        'sl_price' : sl_price,
                                        'pnl_potential_bps' : pnl_potential_bps, # If the trade manages to reach tp_max_percent
                                        'tp_max_percent' : tp_max_percent,
                                        'tp_min_percent' : tp_min_percent,
                                        'tp_max_pnl_est' : tp_max_pnl_est if not param['privacy_first'] else "---",
                                        'tp_min_pnl_est' : tp_min_pnl_est if not param['privacy_first'] else "---",
                                        'sl_pnl_est' : sl_pnl_est if not param['privacy_first'] else "---",
                                        'running_sl_percent_hard' : running_sl_percent_hard,
                                        'filled_amount' : new_pos_from_exchange if not param['privacy_first'] else "---",
                                        'pos' : pos + new_pos_from_exchange if not param['privacy_first'] else "---",
                                        'pos_usdt' : pos_usdt + new_pos_usdt_from_exchange if not param['privacy_first'] else "---",
                                        'fees' : fees if not param['privacy_first'] else "---",
                                        'multiplier' : multiplier,
                                        'entry_duration_ms' : entry_duration_ms,
                                        'indicators' : {}
                                    }
                                for indicator in _all_indicators.keys():
                                    executed_position['position']['indicators'][indicator] = _all_indicators[indicator]

                                pd_position_cache.loc[position_cache_row.name, 'pos'] = pos + new_pos_from_exchange
                                pd_position_cache.loc[position_cache_row.name, 'pos_usdt'] = pos_usdt + new_pos_usdt_from_exchange
                                pd_position_cache.loc[position_cache_row.name, 'status'] = PositionStatus.OPEN.name
                                pos_created = datetime.fromtimestamp(time.time())
                                pd_position_cache.loc[position_cache_row.name, 'created'] = pos_created
                                pd_position_cache.loc[position_cache_row.name, 'trade_age_num_intervals'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'tp_min_crossed'] = None
                                pd_position_cache.loc[position_cache_row.name, 'closed'] = None

                                # Evaluated by trailing_stop_threshold_eval_func, just after allow_entry_final before ENTRY, not just reading off algo_param 
                                pd_position_cache.loc[position_cache_row.name, 'tp_min_percent'] = tp_min_percent
                                pd_position_cache.loc[position_cache_row.name, 'tp_max_percent'] = tp_max_percent

                                pd_position_cache.loc[position_cache_row.name, 'entry_px'] = entry_px
                                pd_position_cache.loc[position_cache_row.name, 'tp_max_target'] = tp_max_price
                                pd_position_cache.loc[position_cache_row.name, 'tp_min_target'] = tp_min_price
                                pd_position_cache.loc[position_cache_row.name, 'sl_price'] = sl_price
                                pd_position_cache.loc[position_cache_row.name, 'max_pnl_potential_bps'] = pnl_potential_bps
                                pd_position_cache.loc[position_cache_row.name, 'close_px'] = None
                                pd_position_cache.loc[position_cache_row.name, 'unreal_live'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'max_unreal_live'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'max_pain'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'max_recovered_pnl'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'pnl_live_bps'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'pnl_open_bps'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'max_unreal_live_bps'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'max_unreal_open_bps'] = 0
                                pd_position_cache.loc[position_cache_row.name, 'running_sl_percent_hard'] = running_sl_percent_hard # We've recalculated 'running_sl_percent_hard', so use it instead of param['sl_hard_percent']
                                pd_position_cache.loc[position_cache_row.name, 'sl_trailing_min_threshold_crossed'] = False
                                pd_position_cache.loc[position_cache_row.name, 'effective_tp_trailing_percent'] = param['default_effective_tp_trailing_percent']
                                pd_position_cache.loc[position_cache_row.name, 'loss_trailing'] = 0

                                pos_entries.append(pos_created)
                                pd_position_cache.at[position_cache_row.name, 'pos_entries'] = pos_entries

                                orderhist_cache_row = {
                                                        'datetime' : dt_now,
                                                        'timestamp_ms' : int(dt_now.timestamp() * 1000),
                                                        'exchange' : exchange_name,
                                                        'ticker' : _ticker,
                                                        'reason' : 'entry',
                                                        'reason2' : None,
                                                        'side' : side,
                                                        'avg_price' : new_pos_usdt_from_exchange/new_pos_from_exchange,
                                                        'amount': abs(new_pos_usdt_from_exchange),
                                                        'pnl' : 0,
                                                        'pnl_bps' : 0,
                                                        'max_unreal_live_bps' : 0,
                                                        'max_pain' : 0,
                                                        'fees' : fees,
                                                        'slippage_bps' : slippage_bps,
                                                        'remarks' : None
                                                    }
                                orderhist_cache = pd.concat([orderhist_cache, pd.DataFrame([orderhist_cache_row])], axis=0, ignore_index=True)

                                log(executed_position)
                                dispatch_notification(title=f"#entry {param['current_filename']} {gateway_id} Entry succeeded. {_ticker} {side} {param['amount_base_ccy'] if not param['privacy_first'] else '---'} (USD amount: {amount_filled_usdt if not param['privacy_first'] else '---'}) @ {entry_px}", message=executed_position['position'], footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                                ob_key : str = f"orderbooks:entry:{_ticker}:{exchange_name}:{ob['timestamp']}"
                                if "/" in _ticker or ":" in _ticker:
                                    base_ccy : str = _ticker.split('/')[0].split(':')[0]
                                    ob_key = f"orderbooks:entry:{base_ccy}:{exchange_name}:{ob['timestamp']}"
                                redis_client.set(name=ob_key, value=json.dumps(ob).encode('utf-8'), ex=int(param['mds']['redis']['ob_ttl_ms']/1000))

                                dump_candles_to_redis(
                                    redis_client = redis_client,
                                    pd_hi_candles_w_ta = pd_hi_candles_w_ta,
                                    pd_lo_candles_w_ta = pd_lo_candles_w_ta,
                                    ticker = _ticker,
                                    exchange_name = exchange_name,
                                    timestamp_ms = int(dt_now.timestamp() * 1000),
                                    entry_or_exit = 'entry',
                                    ttl_ms = param['mds']['redis']['candles_ttl_ms']
                                )
                                    
                                any_entry = True
                
                if pos!=0 and pos_status==PositionStatus.OPEN.name and tp_min_percent!=-1:
                    '''
                    algo_param['tp_min_percent'] and algo_param['tp_max_percent'] == -1 indicates trailing_stop_threshold_eval lambda continually adjust targets.
                    In first iteration, before entry and after exit: tp_min_percent and tp_max_percent are initialized to algo_param -1.
                    Thus execute the following block only AFTER entries. 
                    '''
                    tp_min_breached : bool = False
                    if param['tp_min_threshold_mode']=="open" and (max_unreal_open_bps/100)>=tp_min_percent:
                        tp_min_breached = True # use max_unreal_open_bps to avoid spikes
                    elif param['tp_min_threshold_mode']=="live" and (max_unreal_live_bps/100)>=tp_min_percent:
                        tp_min_breached = True # This here, deviates from backtest_core. In backtest_core: pnl_percent_notional = unrealized_pnl_open / current_position_usdt * 100, and pnl_percent_notional>=tp_min_percent to trigger trailing stop (look for 'calc_eff_trailing_sl')

                    '''
                    Have a look at this for a visual explaination how "Gradually tightened stops" works:
                        https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/manual/trading_util_tests.ipynb
                    '''
                    if (
                        tp_min_breached
                        or (
                            pnl_percent_notional<0 
                            and max_recovered_pnl_percent_notional>=param['recover_min_percent']
                            and abs(max_pain_percent_notional)>=param['recover_max_pain_percent']
                        ) # Taking 'abs': Trailing stop can fire if trade moves in either direction - if your trade is losing trade.
                    ):
                        _effective_tp_trailing_percent = calc_eff_trailing_sl(
                            tp_min_percent = tp_min_percent,
                            tp_max_percent = tp_max_percent,
                            sl_percent_trailing = param['sl_percent_trailing'],
                            pnl_percent_notional = max_unreal_open_bps/100 if param['tp_min_threshold_mode']=="open" else max_unreal_live_bps/100, # Note: Use [max]_unrealized_pnl_percent, not unrealized_pnl_percent!
                            default_effective_tp_trailing_percent = param['default_effective_tp_trailing_percent'],
                            linear=param['trailing_stop_mode'],
                            pow=param['non_linear_pow']
                        )

                        # Once pnl pass tp_min_percent, trailing stops will be activated. Even if pnl fall back below tp_min_percent.
                        _effective_tp_trailing_percent = min(effective_tp_trailing_percent, round(_effective_tp_trailing_percent, 2))

                        # Let it fly, don't tighten it to zero.
                        effective_tp_trailing_percent = max(param['min_effective_tp_trailing_percent'], _effective_tp_trailing_percent)

                        if not sl_trailing_min_threshold_crossed:
                            pos_tp_min_crossed = dt_now
                            sl_trailing_min_threshold_crossed = True
                            pd_position_cache.loc[position_cache_row.name, 'tp_min_crossed'] = pos_tp_min_crossed
                            pd_position_cache.loc[position_cache_row.name, 'sl_trailing_min_threshold_crossed'] = sl_trailing_min_threshold_crossed

                            msg = {
                                'ticker' : _ticker,
                                'side' : pos_side.name,
                                'mid' : mid,
                                'entry_px' : entry_px,
                                'tp_min_threshold_mode' : param['tp_min_threshold_mode'],
                                'pnl_open_bps' : pnl_open_bps,
                                'pnl_live_bps' : pnl_live_bps,
                                'max_unreal_open_bps' : max_unreal_open_bps,
                                'max_unreal_live_bps' : max_unreal_live_bps,
                                'tp_min_percent' : tp_min_percent,
                                'tp_max_percent' : tp_max_percent,
                                'sl_percent_trailing' : param['sl_percent_trailing'],
                                'effective_tp_trailing_percent' : effective_tp_trailing_percent
                            }
                            log(msg, LogLevel.CRITICAL)
                            dispatch_notification(title=f"#tpmincross {param['current_filename']} {param['gateway_id']} sl_trailing_min_threshold_crossed: True for {_ticker}!", message=msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                        pd_position_cache.loc[position_cache_row.name, 'effective_tp_trailing_percent'] = effective_tp_trailing_percent

                        log(f"calc_eff_trailing_sl tp_min_percent: {tp_min_percent}, tp_max_percent: {tp_max_percent}, sl_percent_trailing: {param['sl_percent_trailing']}, max_unreal_open_bps: {max_unreal_open_bps}, effective_tp_trailing_percent: {effective_tp_trailing_percent}")


                # STEP 2. Unwind position
                tp = False
                sl = False
                if pos!=0 and pos_status==PositionStatus.OPEN.name and abs(pos_usdt)>param['residual_pos_usdt_threshold']:
                    reason : str = None
                    if unreal_live>0:
                        if lo_candles_valid:
                            start_tp_eval = time.time()
                            kwargs = {k: v for k, v in locals().items() if k in tp_eval_func_params}
                            tp_final = tp_eval_func(**kwargs)
                            elapsed_ms_tp_eval = int((time.time() - start_tp_eval) * 1000)
                            log(f"elapsed_ms_tp_eval: {elapsed_ms_tp_eval}")

                        else:
                            # tp_eval_func may use candles, so below a fall back mechanism
                            if pos_side==OrderSide.BUY:
                                tp_final = True if mid>=tp_max_target else False
                            elif pos_side==OrderSide.SELL:
                                tp_final = True if mid<=tp_max_target else False

                        if effective_tp_trailing_percent==0:
                            tp_final = True
                        tp_trailing_stop = True if loss_trailing>=effective_tp_trailing_percent else False

                        # Potentially let the order to take deeper TP: exclude tp_final
                        # This here, deviates from backtest_core.
                        # tp = tp_final or tp_trailing_stop
                        tp = tp_trailing_stop

                        if (not tp) and (param['max_trade_age_num_intervals'] and trade_age_num_intervals>param['max_trade_age_num_intervals']):
                            tp = True

                        if tp_final:
                            reason = f"tp_max_target {tp_max_target} reached."
                        elif tp_trailing_stop:
                            reason = f"Trailing stop fired. tp_min_target: {tp_min_target}, loss_trailing: {loss_trailing}, effective_tp_trailing_percent: {effective_tp_trailing_percent}"
                        elif param['max_trade_age_num_intervals'] and trade_age_num_intervals>param['max_trade_age_num_intervals']:
                            reason = f"TP. trade_age_num_intervals {trade_age_num_intervals} exceeds max_trade_age_num_intervals {param['max_trade_age_num_intervals']}"

                    else:
                        if abs(pnl_live_bps/100)>=running_sl_percent_hard:
                            sl = True
                            reason = "Hard stop"
                        elif param['max_trade_age_num_intervals'] and trade_age_num_intervals>param['max_trade_age_num_intervals']:
                            sl = True
                            reason = f"SL. trade_age_num_intervals {trade_age_num_intervals} exceeds max_trade_age_num_intervals {param['max_trade_age_num_intervals']}"


                if tp or sl:
                    log(f"******** EXIT (loop# {loop_counter}) ********")
                    
                    exit_positions : List[DivisiblePosition] = [
                        DivisiblePosition(
                            ticker = _ticker,
                            side = 'sell' if pos_side==OrderSide.BUY else 'buy',
                            amount = abs(pos),
                            leg_room_bps = param['leg_room_bps'],
                            order_type = param['order_type'],
                            slices = param['exit_slices'],
                            wait_fill_threshold_ms = param['exit_wait_fill_threshold_ms'],
                            ref_price = None,
                            max_slippage_from_ref_price_bps = None,
                            fees_ccy=param['fees_ccy'],

                            reduce_only=True,

                            expected_pos_after_execution=0 # @todo: for multi-slice exits, this may not be zero
                        )
                    ]

                    position_summary['pos_side'] = pos_side.name # Original side!
                    
                    log(
                        pformat(
                            {
                                "reason" : reason,
                                "pnl_live_bps" : pnl_live_bps,
                                "mid" : mid,
                                "tp_max_target" : tp_max_target,
                                "running_sl_percent_hard" : running_sl_percent_hard,
                                "loss_trailing" : loss_trailing,
                                "effective_tp_trailing_percent" : effective_tp_trailing_percent,
                                "tp_min_percent" : tp_min_percent,
                                "tp_max_percent" : tp_max_percent,
                                "unreal_live" : unreal_live,
                                "unrealized_pnl_open" : unrealized_pnl_open,
                                "pos" : pos,
                                "pos_usdt" : pos_usdt
                            }, indent=2, width=100
                        )
                    )

                    closing_start_timestamp = datetime.now().timestamp()
                    executed_positions : Union[Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES], None] = execute_positions(
                                                                                                                    redis_client=redis_client,
                                                                                                                    positions=exit_positions,
                                                                                                                    ordergateway_pending_orders_topic=ordergateway_pending_orders_topic,
                                                                                                                    ordergateway_executions_topic=ordergateway_executions_topic
                                                                                                                )
                    if executed_positions:
                        executed_position_close = executed_positions[0] # We sent only one DivisiblePosition.
                        if executed_position_close['done']:
                            if pos_side==OrderSide.BUY:
                                closed_pnl = (executed_position_close['average_cost'] - entry_px) * pos
                            else:
                                closed_pnl = (entry_px - executed_position_close['average_cost']) * abs(pos)
                            closed_pnl = round_to_sigfigs(closed_pnl, sigfigs=6)
                            
                            exit_px = executed_position_close['average_cost']
                            new_pos_from_exchange = pos + executed_position_close['filled_amount']
                            new_pos_usdt_from_exchange = new_pos_from_exchange * exit_px
                            fees = executed_position_close['fees']
                            done_timestamp_ms = executed_position_close['done_timestamp_ms']

                            pnl_bps = round(closed_pnl/abs(pos_usdt) *10000, 2) if pos_usdt!=0 else 0

                            # To make it more bullet proof: For whatever reason average_cost is zero?
                            slippage_bps = round( (max(exit_px, mid)/min(exit_px, mid) -1) * 10000, 2) if exit_px!=0 else None
                            if pos_side==OrderSide.BUY:
                                # negative slippage is to your favor
                                slippage_bps = (-1 * slippage_bps) if slippage_bps and exit_px>mid else slippage_bps
                            else:
                                # negative slippage is to your favor
                                slippage_bps = (-1 * slippage_bps) if slippage_bps and exit_px<mid else slippage_bps

                            closing_duration_ms = round(( (done_timestamp_ms/1000) - closing_start_timestamp ) *1000, 3)

                            executed_position_close['position'] = {
                                'loop_counter' : loop_counter,
                                'status' : 'TP' if tp else 'SL',
                                'entry_px' : entry_px,
                                'exit_px' : exit_px,
                                'mid' : mid,
                                'slippage_bps' : slippage_bps,
                                'amount_base_ccy' : executed_position_close['filled_amount'] if not param['privacy_first'] else "---",
                                'pnl' : closed_pnl if not param['privacy_first'] else "---",
                                'pnl_bps' : pnl_bps,
                                'fees' : fees if not param['privacy_first'] else "---",
                                'max_unreal_live_bps' : max_unreal_live_bps,
                                'max_pain' : max_pain if not param['privacy_first'] else "---",
                                'running_sl_percent_hard' : running_sl_percent_hard,
                                'loss_trailing' : loss_trailing,
                                'effective_tp_trailing_percent' : effective_tp_trailing_percent,
                                'created' : pos_created.strftime("%Y%m%d %H:%M:%S") if pos_created else None,
                                'tp_min_crossed' : pos_tp_min_crossed.strftime("%Y%m%d %H:%M:%S") if pos_tp_min_crossed else None,
                                'closed' : dt_now.strftime("%Y%m%d %H:%M:%S"),
                                'reason' : reason,
                                'closing_duration_ms' : closing_duration_ms,
                                'indicators' : {}
                            }
                            for indicator in _all_indicators.keys():
                                executed_position_close['position']['indicators'][indicator] = _all_indicators[indicator]

                            new_status = PositionStatus.SL.name if closed_pnl<=0 else PositionStatus.CLOSED.name
                            pd_position_cache.loc[position_cache_row.name, 'pos'] = new_pos_from_exchange
                            pd_position_cache.loc[position_cache_row.name, 'pos_usdt'] = new_pos_usdt_from_exchange
                            pd_position_cache.loc[position_cache_row.name, 'status'] = new_status
                            pd_position_cache.loc[position_cache_row.name, 'closed'] = dt_now
                            pd_position_cache.loc[position_cache_row.name, 'trade_age_num_intervals'] = trade_age_num_intervals
                            pd_position_cache.loc[position_cache_row.name, 'close_px'] = exit_px
                            pd_position_cache.loc[position_cache_row.name, 'unreal_live'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'max_unreal_live'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'max_pain'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'max_recovered_pnl'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'pnl_live_bps'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'pnl_open_bps'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'max_unreal_live_bps'] = 0
                            pd_position_cache.loc[position_cache_row.name, 'max_unreal_open_bps'] = 0
                            
                            pd_position_cache.at[position_cache_row.name, 'pos_entries'] = []
                            pd_position_cache.loc[position_cache_row.name, 'running_sl_percent_hard'] = param['sl_hard_percent']
                            pd_position_cache.loc[position_cache_row.name, 'sl_trailing_min_threshold_crossed'] = False
                            pd_position_cache.loc[position_cache_row.name, 'effective_tp_trailing_percent'] = param['default_effective_tp_trailing_percent']
                            
                            pd_position_cache.loc[position_cache_row.name, 'loss_trailing'] = 0
                            
                            tp_max_percent  = param['tp_max_percent']
                            tp_min_percent  = param['tp_min_percent']

                            # Strategy lambdas may reference 'this_ticker_open_trades'
                            this_ticker_open_trades.clear()

                            orderhist_cache_row = {
                                        'datetime' : dt_now,
                                        'timestamp_ms' : int(dt_now.timestamp() * 1000),
                                        'exchange' : exchange_name,
                                        'ticker' : _ticker,
                                        'reason' : new_status,
                                        'reason2' : reason,
                                        'side' : 'sell' if pos_side==OrderSide.BUY else 'buy',
                                        'avg_price' : exit_px,
                                        'amount': abs(new_pos_usdt_from_exchange),
                                        'pnl' : closed_pnl,
                                        'pnl_bps' : closed_pnl/abs(pos_usdt) *10000 if pos_usdt!=0 else 0,
                                        'max_unreal_live_bps' : max_unreal_live_bps,
                                        'max_pain' : max_pain,
                                        'fees' : fees,
                                        'slippage_bps' : slippage_bps,
                                        'remarks' : None
                                    }
                            orderhist_cache = pd.concat([orderhist_cache, pd.DataFrame([orderhist_cache_row])], axis=0, ignore_index=True)

                            log(executed_position_close)
                            dispatch_notification(title=f"#exit {param['current_filename']} {param['gateway_id']} {'TP' if tp else 'SL'} on {_ticker} {pos_side.name} succeeded. pnl_bps (Before fees): {pnl_bps}", message=executed_position_close['position'], footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

                            ob_key : str = f"orderbooks:exit:{_ticker}:{exchange_name}:{ob['timestamp']}"
                            if "/" in _ticker or ":" in _ticker:
                                base_ccy : str = _ticker.split('/')[0].split(':')[0]
                                ob_key = f"orderbooks:exit:{base_ccy}:{exchange_name}:{ob['timestamp']}"
                            redis_client.set(name=ob_key, value=json.dumps(ob).encode('utf-8'), ex=int(param['mds']['redis']['ob_ttl_ms']/1000))

                            dump_candles_to_redis(
                                redis_client = redis_client,
                                pd_hi_candles_w_ta = pd_hi_candles_w_ta,
                                pd_lo_candles_w_ta = pd_lo_candles_w_ta,
                                ticker = _ticker,
                                exchange_name = exchange_name,
                                timestamp_ms = int(dt_now.timestamp() * 1000),
                                entry_or_exit = 'exit',
                                ttl_ms = param['mds']['redis']['candles_ttl_ms']
                            )

                            any_exit = True

                        else:
                            dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} Exit execution failed. {_ticker} {pos_side.name}", message=executed_position_close, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)
                            break

                log(f"loop# {loop_counter} ({loop_elapsed_sec} sec) [{gateway_id}]", log_level=LogLevel.INFO)
                if (loop_counter%100==0) or (any_entry or any_exit): 
                    log(f"[position update]", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'exchange':'pos_entries'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'tp_min_percent':'sl_hard_percent'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'entry_px':'close_px'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'ob_mid':'level_above'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'unreal_live':'max_unreal_open_bps'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, 'running_sl_percent_hard':'loss_trailing'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)

                else:
                    print(f"[position update]")
                    print(f"{tabulate(pd_position_cache.loc[:, 'exchange':'pos_entries'], headers='keys', tablefmt='psql')}")
                    print(f"{tabulate(pd_position_cache.loc[:, 'tp_min_percent':'sl_hard_percent'], headers='keys', tablefmt='psql')}")
                    print(f"{tabulate(pd_position_cache.loc[:, 'entry_px':'close_px'], headers='keys', tablefmt='psql')}")
                    print(f"{tabulate(pd_position_cache.loc[:, 'ob_mid':'level_above'], headers='keys', tablefmt='psql')}")
                    print(f"{tabulate(pd_position_cache.loc[:, 'unreal_live':'max_unreal_open_bps'], headers='keys', tablefmt='psql')}")
                    print(f"{tabulate(pd_position_cache.loc[:, 'running_sl_percent_hard':'loss_trailing'], headers='keys', tablefmt='psql')}")

                if (
                    (loop_counter%100==0 or lo_candles_interval_rolled)
                    and hi_candles_valid 
                    and lo_candles_valid # Sometimes when you started strategy_executor just when lo_candles rolled
                ):
                    if lo_candles_interval_rolled:
                        log(f"candles_provider #lo_candles_interval_rolled! Latest: {lo_row['datetime']} lo_row_timestamp_ms: {lo_row_timestamp_ms}")
                    else:
                        log(f"[indicators]")
                    log(f"{tabulate(pd_position_cache.loc[:, 'lo_row:datetime':'hi_row_tm1:id'], headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                    log(f"{tabulate(pd_position_cache.loc[:, strategy_indicators[0]:].transpose(), headers='keys', tablefmt='psql')}", log_level=LogLevel.INFO)
                else:
                    if hi_candles_valid and lo_candles_valid: # Sometimes when you started strategy_executor just when lo_candles rolled
                        print(f"{tabulate(pd_position_cache.loc[:, 'lo_row:datetime':'hi_row_tm1:id'], headers='keys', tablefmt='psql')}")
                        print(f"{tabulate(pd_position_cache.loc[:, strategy_indicators[0]:].transpose(), headers='keys', tablefmt='psql')}")

                # https://redis.io/docs/latest/commands/set/
                redis_client.set(name=position_topic, value=json.dumps(position_summary).encode('utf-8'), ex=int(param['mds']['redis']['position_summary_ttl_ms']/1000))

                def _safe_update_cache(
                    file_name : str,
                    df
                ):
                    bak_file_name : str = file_name + ".bak" 
                    if os.path.exists(bak_file_name):
                        os.remove(bak_file_name)
                    if os.path.exists(file_name):
                        os.rename(file_name, bak_file_name)
                    df.to_csv(file_name)
                if (loop_counter%100==0) or (any_entry or any_exit or other_cache_updates):
                    _safe_update_cache(
                        file_name  = position_cache_file_name.replace("$GATEWAY_ID$", gateway_id),
                        df = pd_position_cache
                    )

                if any_entry or any_exit:
                    _safe_update_cache(
                        file_name  = orderhist_cache_file_name.replace("$GATEWAY_ID$", gateway_id),
                        df = orderhist_cache
                    )
                    
                    if any_exit and param['one_shot_only']:
                        log(f"one_shot_only: {param['one_shot_only']}, Exiting strategy.", log_level=LogLevel.INFO)
                        break
        
            except (RequestTimeout, HTTPError, ExchangeNotAvailable) as connectivity_error:
                err_msg = f"#connectivity Connectivity issue? Exchange down? {connectivity_error} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}"
                if len(connectivity_errors)<param['max_num_connectivity_errors']:
                    # Generally no need react right away. Wait how long? Depends on how fast you trade really. Adjust 'max_num_connectivity_errors' where appropriate.
                    connectivity_errors.append(datetime.now().timestamp())
                    log(err_msg, log_level=LogLevel.WARNING)

                else:
                    log(err_msg, log_level=LogLevel.ERROR)

                    connectivity_errors.clear()
                    dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} error.", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.ERROR, logger=logger)
                    
            except Exception as loop_err:
                err_msg = f"Error: {loop_err} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}"
                log(err_msg, log_level=LogLevel.ERROR)

                duplicate_error = False
                ts = datetime.now().timestamp()

                tb = traceback.extract_tb(loop_err.__traceback__)
                last_frame = tb[-1] if tb else None
                error_key = f"{type(loop_err).__name__}:{last_frame.lineno}" if last_frame else type(loop_err).__name__
                
                if error_key not in generic_errors:
                    generic_errors[error_key] = [ ts ]

                else:
                    generic_errors[error_key].append(ts)

                    num_errors_of_this_category = len(generic_errors[error_key])
                    first_occurrence  = generic_errors[error_key][0]
                    elapsed_since_first_sec = ts - first_occurrence
                    message_per_sec = num_errors_of_this_category / elapsed_since_first_sec if elapsed_since_first_sec>0 else 0 # For example, two messages in three min (180 sec) elapsed. That's 0.01111. two messages in five min is 0.0067.

                    if message_per_sec>param['max_num_unique_error_per_sec']:
                        duplicate_error = True

                    if len(generic_errors[error_key])%1000==0:
                        generic_errors.pop(error_key)
                
                if not duplicate_error:
                    dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} error. {_ticker}", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.ERROR, logger=logger)
                
            finally:
                if (not block_entries or pos!=0):
                    time.sleep(int(param['loop_freq_ms']/1000))
                else:
                    log(f"Sleep little longer! block_entries: {block_entries}, pos: {pos}") 
                    time.sleep(10)
                
                if loop_counter>0 and loop_counter%100==0:
                    try:
                        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

                        plt.clear_figure()
                        plt.theme("dark")
                        plt.plotsize(70, 18)
                        plt.hist(
                            loop_duration_sec_history,
                            bins=20,
                            color="cyan",
                            marker="█"
                        )
                        plt.title("Loop Duration (sec) Histogram")
                        plt.xlabel("Duration (sec)")
                        plt.ylabel("Frequency")
                        
                        plt.clear_color()
                        f = io.StringIO()
                        with redirect_stdout(f):
                            plt.show()
                        histogram_plot_text = f.getvalue()
                        cleaned_histogram_plot_text = ansi_escape.sub('', histogram_plot_text)

                        logger.info("[loop_duration_sec_history]")
                        logger.info(cleaned_histogram_plot_text)
                        
                        loop_duration_sec_history.clear()

                    except Exception as suckit_err:
                        pass
                    
                if loop_counter==0 or loop_counter%1000==0:
                    try:
                        files_purged : List[str] = purge_old_file(
                            dir = param['current_dir'],
                            filename_regex_list = param['housekeep_filename_regex_list'],
                            max_age_sec = param['housekeep_max_age_sec']
                        )
                        for file_purged in files_purged:
                            log(f"Purged: {file_purged}", log_level=LogLevel.INFO)
                    except Exception as housekeep_err:
                        log(f"Error while purging old files... {housekeep_err}", log_level=LogLevel.ERROR)
                
                loop_counter = loop_counter + (1 if lo_candles_valid else 0)

asyncio.run(
    main()
)