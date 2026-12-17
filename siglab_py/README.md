# [**siglab_py**](https://pypi.org/project/siglab-py) 
The repo include all the infrastructure code necessary to backtest a trading strategy, and to trade it live. "Infrastructure" means 

+ fetching candles and order books

+ fetching the [**economic calendar**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/economic_calendar_provider.py) (macro releases: print time, actual -vs- consensus, direction of surprise)

+ indicators calculation

+ [**back test**](https://docs.google.com/document/d/1H75O-OhPzHAzVPeFSm7DDjXEaqzvVZFnAcYM48-QZNo) engine

Drill down into back tests results with [**bacttest_trades_viewer**](https://github.com/r0bbar/siglab/blob/master/siglab_py/backtests/backtest_trades_viewer.ipynb)

+ [**order gateway**](https://medium.com/@norman-lm-fung/standalone-order-gateway-on-top-of-ccxt-576680a2d603) - dispatch orders to exchanges. 

+ [**strategy_executor**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py) - Take the lamdba functions with entry/TP/SL logic from back tests, use them in live algo. Ensure backtest-vs-live correspondence. (usage instructions top of scripts, as with most other scripts in this repo)

+ [**orderhist_cache_viewer**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/orderhist_cache_viewer.ipynb) - Post-trade analysis: Everything from slippages, pnl distribution (before/after fees), pnl curve, fees distribution (taker -vs- maker), hitratio, drawdowns, Sharpe/Sortino ratio’s… etc.

**siglab_py** is your shortest path to setup a quantitative trading desk, from signal to backtests, research, to live execution and post-trade analysis.

![Overall Architecture](https://github.com/r0bbar/siglab/blob/master/siglab_py/siglab_py.jpg)

The **top** part of above diagram is to illustrate **candles_provider** pull candles into Redis. **candles_ta_provider** picks up the candles from Redis, then publish candles with TA calculated, back into Redis. Same for **order_book_provider**, orderbooks fetched are published to Redis for strategies consumption.

The **bottom** part of the diagram says: **Trading Strategy** (You write this) publish orders (JSON format) to Redis (Blue arrows). These pending orders are picked up by **gateway.py** from Redis. **gateway.py** then send them to Exchanges (Red arrow). Executions come back to **gateway.py**, which publishes them to Redis (Green arrow). **Trading Strategy** picks up executions from Redis and update position cache.

It consists of Four primary components.

## 1. Under [**market_data_providers**](https://github.com/r0bbar/siglab/tree/master/siglab_py/market_data_providers)

[**orderbooks_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/orderbooks_provider.py): fetches orderbooks from exchanges. Orderbooks are published to redis under topic 'orderbooks_$SYMBOL$_$EXCHANGE$'

[**candles_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/candles_provider.py): fetches candles from exchanges (current implementation only crypto exchanges supported). Candles are published to redis under topic 'candles-$DENORMALIZED_SYMBOL$-$EXCHANGE_NAME$-$INTERVAL$'. Please look at **market_data_util.py**.

[**candles_ta_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/candles_ta_provider.py): calculate technical indicators from candles_provider (Fetched from redis). TA calculations are published back to redis for strategy consumption. Please look at analytic_util.py

TAs computed (This is an expanding list):

+ Basic SMA/EMA/VWAP (And slopes)

+ EMA crosses

+ ATR, std, log return, historical vols

+ Bollinger bands

+ FVG

+ Hurst Exponent

+ RSI, MFI

+ MACD

+ Fibonacci

+ Inflections points: where 'close' crosses EMA from above or below.

+ [Levels (Simple rounded numbers, not Volume Profiles)](https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/unit/simple_math_tests.py)

+ [Volume Profiles and Value Area (analytic_util.compute_volume_profile and compute_value_area)](https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/unit/analytic_util_tests.py)

[**aggregated_orderbook_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/aggregated_orderbook_provider.py) persists orderbook snapshots in redis. [**strategy_executor**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py) also takes orderbook snapshots on entries and exits. Feed snapshots you collected to your lambdas. 
[**orderbook_util**](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/orderbook_util.py) provides basic order book analytics. For orderbook snapshots time-series visualization, use [**orderbook_ts_exploratory.ipynb**](https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/manual/orderbook_ts_exploratory.ipynb). The example shows for $100k notional, if you're trading Binance, spread ~ 3 bps during weekdays, and substantially higher on weekend's. Trade friction depends on:

+ where you trade

+ what you trade

+ time you trade 

+ size you intend to trade (Thus [**process_archived_ob.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/process_archived_ob.py) takes a couple arguments, one of those is --order_notional)

Traders need look beyond best_spread_bps (i.e. spread between best bid and best ask) for acccurate estimation of actual trade frictions. [**aggregated_orderbook_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/aggregated_orderbook_provider.py) supports scanning orderbooks from multiple exchanges, use it to find where's the best place to trade, where you can find the tightest spreads.


[**deribit_options_expiry_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/deribit_options_expiry_provider.py) monitoring-incoming-deribit-open-interest-fd8c8d596ca0

[market_data_util](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/market_data_util.py) **fetch_candles** contains implementation to grab candles from exchanges/market data providers. **fetch_candles** uses a sliding window technique fetching say 100 candles each batch from start to end. This is because all exchanges restrict how many candles you can get in a single fetch. It optionally support back dated ticker changes, for example XAUT/USDT:USDT to XAU/USDT:USDT from OKX on 15 Jan 2026. User need supply 'ticker_change_map'. **Example on Usage?** [market_data_util_tests.py](https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/integration/market_data_util_tests.py)

For **crypto**, candles and live order books are free. You just need setup API keys. For tradfi RWAs, **siglab_py** integrated with [polygon.io](polygon.io). Many exchanges listed popular RWAs (QQQ, SPCX, SNDK, AMZN, TSLA, XAU, XAG... list goes on) by 2026. The caveat is: History is shallow (well, it only goes back to 2026). By integrating with [polygon.io](polygon.io), you have years of candles for back tests that would otherwise be unavailable. Look for **PolygonMarketDataProvider** under [**market_data_util**](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/market_data_util.py)

```
from siglab_py.util.market_data_util import fetch_candles

start_date : datetime = datetime(2024,1,1)
end_date : datetime = datetime(2024,12,31)

param = {
    'apiKey' : None,
    'secret' : None,
    'password' : None,
    'subaccount' : None,
    'rateLimit' : 100,    # In ms
    'options' : {
        'defaultType': 'swap'
    }
}

exchange : Exchange = okx(param)
normalized_symbols = [ 'BTC/USDT:USDT' ]
pd_candles: Union[pd.DataFrame, None] = fetch_candles(
    start_ts=start_date.timestamp(),
    end_ts=end_date.timestamp(),
    exchange=exchange,
    normalized_symbols=normalized_symbols,
    candle_size='1h'
)[normalized_symbols[0]]
```

The code which computes technical indicators is in [analytic_util.compute_candles_stats](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/analytic_util.py). **Example on Usage?** [analytic_util_tests.py](https://github.com/r0bbar/siglab/blob/master/siglab_py/tests/unit/analytic_util_tests.py)

```
from siglab_py.util.analytic_util import compute_candles_stats
csv_path = "..."
pd_candles : pd.DataFrame = pd.read_csv(csv_path)
compute_candles_stats(
    pd_candles=pd_candles,
    boillenger_std_multiples=2,
    sliding_window_how_many_candles=20,
    pypy_compat=True
)

expected_columns = [
            'exchange', 'symbol', 'timestamp_ms', 
            'open', 'high', 'low', 'close', 'volume', 'datetime', 'datetime_utc', 
            'year', 'month', 'day', 'hour', 'minute', 'dayofweek', 'week_of_month', 
            'apac_trading_hr', 'emea_trading_hr', 'amer_trading_hr', 
            'pct_chg_on_close', 
            'apac_session_open', 'apac_session_close', 'emea_session_open', 'emea_session_close', 'amer_session_open', 'amer_session_close', 
            'apac_session_high', 'emea_session_high', 'amer_session_high', 'apac_session_low', 'emea_session_low', 'amer_session_low',
            'close_bucket', 'candle_height', 'candle_body_height', 'candle_height_bps', 'candle_body_height_bps', 'ema_candle_body_height_bps', 'ema_candle_body_height_bps_std',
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
assert(pd_candles.columns.to_list()==expected_columns)
```

This list does not include the slopes calculated. Set pypy_compat to False if you want them. This said, set pypy_compat to True only if your parent process (caller code) runs under pypy. It won't give you performance gain. pypy speedups are questionable for pandas-heavy code and not statsmodels compatible.
As a side note, siglab_py also not compatible with Numba: siglab_py uses reflection for Lambda's from both strategy_executor and backtest_core.

Further examples on usage of market_data_util and analytic_util in back tests.

### Examples on using siglab_py in back tests
- Back test: 
    MACD crosses (ETH, 15m bars): https://github.com/r0bbar/siglab/blob/master/siglab_py/backtests/macd_crosses_targets_from_level_15m_tc.py

- Notebook to view equity curve and calc Sharpe: 
    https://github.com/r0bbar/siglab/blob/master/siglab_py/backtests/macd_15m_tc_crypto.ipynb

- backtest_core doc: https://docs.google.com/document/d/1H75O-OhPzHAzVPeFSm7DDjXEaqzvVZFnAcYM48-QZNo


[**ccxt_candles_ta_to_csv**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/ccxt_candles_ta_to_csv.py) 
A simple command line utility to fetch candles from crypto exchanges and dump it to csv. The utility uses [**ccxt**](https://github.com/ccxt/ccxt/blob/master/README.md)under the hood. Calculation of TA (Technical indicators) optional.

[**futu_candles_ta_to_csv.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/futu_candles_ta_to_csv.py), [Futubull version of the same](https://www.futunn.com/). You need Futubull brokerage account for this to work.

[**economic_calendar_provider.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/economic_calendar_provider.py): an economic calendar feed for macro releases (NFP, CPI, PCE, central bank decisions, PMIs...). It writes a normalized calendar csv and publishes the same rows to redis, so a strategy (or **strategy_executor**) can block entries around a print, or trade the surprise.

For every event the feed keeps: print time (UTC-naive `datetime` plus epoch `calendar_item_timestamp_ms` / `calendar_item_timestamp_sec`), `actual`, `forecast` (consensus), `previous`, `importance`, currency, unit, a canonical `event_code` (e.g. `non_farm_payrolls`, `core_inflation_rate_yoy`) and `pos_neg` — the expected direction of the surprise ('bullish' / 'bearish' / 'neutral'), derived from actual -vs- forecast -vs- previous and the event's 'smaller is better' / 'bigger is better' nature (CPI: smaller is better, GDP: bigger is better). The `event_code` table and the `event_posneg_map` are what you extend to teach the feed about a new release.

Data sources, all free, no paid vendor:

+ **TradingView** economic calendar endpoint — primary source: exact print time, actual, forecast, previous, importance. Keyless.
+ **FRED** (St. Louis Fed, free api key) — guard rail, not a source of times: release dates only (no time of day, no consensus), used to assert that no release date was silently missed. Optionally plants a placeholder row for a real gap.
+ an **OpenAI compatible LLM endpoint** — optional, off by default: only asked for a window when the primary source returns nothing (`--llm_fallback Y`), or explicitly selected as the source (`--calendar_source llm`). This is the only part that costs tokens.

Polling regime: a full refresh once a day (archive window, default 90 days back / 31 days ahead), plus a fast poll every `--poll_interval_sec` (10s default) from the scheduled print time of a pending event until its `actual` is released, then back to idle until the next pending print. When an `actual` lands the feed dispatches an `#econprint` notification (via `siglab_py.util.notification_util.dispatch_notification`; one webhook url per log level: `--notification_info_url`, `--notification_critical_url`, `--notification_alert_url`).

Redis (a local redis on localhost:6379 is required; the feed keeps running, logs only, when redis is unreachable):

+ `--full_economic_calendars_topic` — the calendar inside the archive window, as a json list SET under the topic key (refreshed every loop pass, TTL `--redis_ttl_ms`). This is what `strategy_executor` reads with `fetch_economic_events(redis_client, topic)`; filter on `event_code`, `region` and `calendar_item_timestamp_ms`.
+ `--current_economic_calendars_topic` — only the events within +/- `--num_intervals_current_ecoevents` hours around now.

Usage, the full argument list, `launch.json` snippets and a batch file template are at the top of the script. `--dry_run Y --run_once Y` is an offline smoke test: no network, no keys, writes a fixture calendar. Optional `manual_events.txt` (one event per line: `dt,timezone,region,desc,posneg`) lets you add hand-scheduled events to the same feed.

**Other utilities**

[Gradually Tightened Trailing Stops ** calc_eff_trailing_sl**](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/trading_util.py)

[**simple_price_alert**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/simple_price_alert.py)

[**rss_headlines_provider**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/rss_headlines_provider.py)

[**tg_monitor**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/tg_monitor.py) to monitor Telegram channel.

[**google_monitor**](https://github.com/r0bbar/siglab/blob/master/siglab_py/market_data_providers/google_monitor.py) to monitor market via Google API.

a. Save (and accumulate) messages to message cache file (No duplicates) for further analysis.

b. If any of keywords in message_keywords_filter matches words in message (--message_keywords_filter):
- Publish to redis for strategy consumption, topic: param['mds']['topics']['tg_alert']
- Dispatch slack alert
- If scripts runs on Windows, play a wav file (Feels free make modification play sounds on Ubuntu for example)


## 2. Under [**ordergateway**](https://github.com/r0bbar/siglab/tree/master/siglab_py/ordergateway)

![Orderflow Architecture](https://github.com/r0bbar/siglab/blob/master/siglab_py/siglab_py_ordergateway.jpg)


[**gateway.py** (pypy compatible)](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py): This is a standalone order gateway. Current implementation supports a couple crypto exchanges (CEX: binance, okx, bybit, deribit, kraken. DEX: hyperliquid, lighter, and soon Aster). But if you look at [any_exchange.py](https://github.com/r0bbar/siglab/blob/master/siglab_py/exchanges/any_exchange.py), the ultimate goal is to support trading via tradfi brokerages like [**IBKR**](https://www.interactivebrokers.com). To trade exchanges not supported by [**ccxt**](https://github.com/ccxt/ccxt/blob/master/README.md) or tradfi brokerages of your choice, extend [**AnyExchange**](https://github.com/r0bbar/siglab/blob/master/siglab_py/exchanges/any_exchange.py). Example [**Futubull**](https://github.com/r0bbar/siglab/blob/master/siglab_py/exchanges/futubull.py). 


[**gateway.py** (pypy compatible)](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py) has logic to ...

+ Execute orders in slices

+ Round order price and amount to exchange precision 
    (ccxt price_to_precision and amount_to_precision)

+ If you're trading contracts, [gateway.py](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py) will handle contract multipliers for you.

+ Hung limit orders will be cancelled. Remainder are sent as market orders.

+ For limit orders, a more positive **leg_room_bps** means you'd be executing more aggressively (i.e. so your orders get filled). This means Buy at higher price, or Sell at lower price. Limit price is calculated by applying **leg_room_bps** on top of best Bid/Ask, depending on order's side. If you try to send limit order with a positive leg_room_bps, gateway will dispatch the order as Market Order. To send Limit Order: use a negative leg_room_bps.

+ Multiple **DivisiblePosition** executed in **Parallel**, while slices are executed **Sequentially**. Atm, there's no synchronization if you're executing multiple positions. So, first position may have executed 3/10 slices. The second position may have already executed 6/10 slices. If you're entering or unwinding delta neutral positions, burden of making sure both legs of the trade is being executed at same pace is on strategy implementation.

+ Discord notifications on executions and errors.

The idea is, strategies (separate service that you'd build), would send orders (JSON) to [**gateway.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py) via redis, using **DivisiblePosition** and **execute_positions** exposed in [**client.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/client.py).

JSON format client.py execution_positions will publish to Redis (Key: ordergateway_pending_orders_$GATEWAY_ID$):

```
        [
            {
                "ticker": "SUSHI/USDT:USDT",
                "side": "sell",
                "amount": 10,
                "order_type": "limit",
                "leg_room_bps": 5,
                "reduce_only" : False,
                "slices": 5,
                "wait_fill_threshold_ms": 15000,
                "executions": {},
                "filled_amount": 0,
                "average_cost": 0
            }
        ]
```

Set "reduce_only" to False when you're entering into position. Set it to True when you're closing open position.

If you specify "fees_ccy" (Default to None) in DivisiblePosition, response JSON will gather transaction costs from executions.
Alternatively, set gateway.py's parameter "default_fees_ccy" to for example USDT (If you're trading crypto, CEX fees USDT, DEX fees USDC in many cases.)

JSON format gateway.py will publish to Redis, and received by client.py execution_positions (Key: ordergateway_executions_$GATEWAY_ID$)

```
[
    {
        "ticker": "SUSHI/USDT:USDT",
        "side": "sell",
        "amount": 10,
        "order_type": "limit",
        "leg_room_bps": 5,
        "reduce_only" : False,
        "slices": 5,
        "wait_fill_threshold_ms": 15000,
        "executions": {
            "xxx": {    <-- order id from exchange
                "info": { <-- ccxt convention, raw response from exchanges under info tag
                    ...
                },
                "id": "xxx", <-- order id from exchange
                "clientOrderId": "xxx",
                "timestamp": xxx,
                "datetime": "xxx",
                "lastTradeTimestamp": xxx,
                "lastUpdateTimestamp": xxx,
                "symbol": "SUSHI/USDT:USDT",
                "type": "limit",
                "timeInForce": null,
                "postOnly": null,
                "side": "sell",
                "price": 0.8897,
                "stopLossPrice": null,
                "takeProfitPrice": null,
                "triggerPrice": null,
                "average": 0.8901,
                "cost": 1.7802,
                "amount": 2,
                "filled": 2,
                "remaining": 0,
                "status": "closed",
                "fee": {
                    "cost": 0.00053406,
                    "currency": "USDT"
                },
                "trades": [],
                "reduceOnly": false,
                "fees": [
                    {
                        "cost": 0.00053406,
                        "currency": "USDT"
                    }
                ],
                "stopPrice": null,
                "multiplier": 1
            },
            "filled_amount": 10,        <-- aggregates computed by gateway.py by summing up filled amount from slices executed
            "average_cost": 0.88979,    <-- aggregates computed by gateway.py
            "fees" : 0.01,              <-- aggregates computed by gateway.py by summing up fees from slices executed (If DivisiblePosition.fees_ccy specified. Zero otherwise.)
            "pos" : 10                  <-- gateway.py: From exchange.fetch_position (if default_type!=spot. This is in base ccy, we handled multiplier for you), exchange.fetch_balance (if default_type==spot)
        }
            
        ... more executions ...
]
```

The simplest example [**test_ordergateway.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/test_ordergateway.py) (A full example [**tp_algo.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/tp_algo.py) or, the industrialized version of this: [**strategy_executor**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py) on what you need to implement strategy side to send orders, and wait for fills is:

```
from typing import List, Union, Dict
from redis import StrictRedis
from siglab_py.ordergateway.client import DivisiblePosition, execute_positions

redis_client : StrictRedis = StrictRedis(
                    host = 'localhost',
                    port = 6379,
                    db = 0,
                    ssl = False
                )

positions : List[DivisiblePosition] = [
        DivisiblePosition(
            ticker = 'SUSHI/USDT:USDT',
            side = 'sell',
            amount = 10,
            leg_room_bps = 5,
            order_type = 'limit',
            slices=5,
            wait_fill_threshold_ms=15000
        ),
        DivisiblePosition(
            ticker = 'DYDX/USDT:USDT',
            side = 'buy',
            amount = 10,
            leg_room_bps = 5,
            order_type = 'limit',
            slices=5,
            wait_fill_threshold_ms=15000
        )
    ]

gateway_id : str = "hyperliquid_01" 
ordergateway_pending_orders_topic = f"ordergateway_pending_orders_$GATEWAY_ID$"
ordergateway_pending_orders_topic = ordergateway_pending_orders_topic.replace("$GATEWAY_ID$", gateway_id)

ordergateway_executions_topic = "ordergateway_executions_$GATEWAY_ID$"
ordergateway_executions_topic = ordergateway_executions_topic.replace("$GATEWAY_ID$", gateway_id)

executed_positions : Union[Dict, None] = execute_positions(
        redis_client=redis_client,
        positions=positions,
        ordergateway_pending_orders_topic=ordergateway_pending_orders_topic,
        ordergateway_executions_topic=ordergateway_executions_topic
        )
if executed_positions:
    for position in executed_positions:
        print(f"{position['ticker']} {position['side']} amount: {position['amount']} leg_room_bps: {position['leg_room_bps']} slices: {position['slices']}, filled_amount: {position['filled_amount']}, average_cost: {position['average_cost']}, # executions: {len(position['executions'])}, done: {position['done']}, execution_err: {position['execution_err']}
        ") # type: ignore
```

(Remember: set PYTHONPATH=C:\dev\siglab\siglab_py)

From strategy code, you can also access ordergateway.client.**DivisiblePosition** and **execute_positions** by first installing [**siglib_py**](https://pypi.org/project/siglab-py)

```
pip install siglab-py
```
    
#### DivisiblePosition **Slicing**

When strategies want to enter into position(s), you don't send "Orders". From [client side](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/test_ordergateway.py) you should actually be sending a list of DivisiblePosition ("slice" is a property of "DivisiblePosition"). While "positions" are executed in **Parallel** (Think of delta neutral spread trades? Example above we long SUSHI perp, short DYDX. You'd like the two legs to be executed concurrently.), "slices" are executed **Sequentially**. 

#### Last slice

Last slice amount is clipped to **remainder** of whatever that needs to add up to DivisiblePosition.amount. And also, amount on last slice need be >= min amount specified by exchanges, otherwise that last slice will be skipped.

Further, a note on entry vs exit:

+ When you Enter into a position: You are thinking in USD. You'd want to deploy $xxx to buy BTC for example. Traders generally think of "amount" in USD. 

+ When you Exit from a position: You'd unwind the BTC you have, back into USD. Traders generally think of amount in base currency. BTC for example.

**DivisiblePosition.amount** is always in base currency. Not USD. Not number of contracts.

That's a strategy concern, and gateway.py don't handle that for you.


#### Slice order amount

gateway.py argument 'order_amount_randomize_max_pct' adds small variance to sliced order amounts (Default max 10% on sliced amount) to cover your track in order executions, this is useful especially when executing bigger orders during quieter hours.

#### Dry Run

[**gateway.py** (pypy compatible)](https://github.com/r0bbar/siglab/blob/master/siglab_py/ordergateway/gateway.py) has a parameter 'dry_run'. If set to True, it won't actually send orders out to exchange. Instead, it'd respond by faking some fills. This is for integration testing.

The spirit of the implementation is to have a very very simple standalone order gateway, which is separate from strategy implementation. Strategies implementation should only have entry/exit logic. Strategy concerns, and Execution concerns should be separate.


## 3. Under [**backtest_core**](https://github.com/r0bbar/siglab/tree/master/siglab_py/backtests)

**backtest_core** doc is [here](https://docs.google.com/document/d/1H75O-OhPzHAzVPeFSm7DDjXEaqzvVZFnAcYM48-QZNo)


**backtest_core** basic usage instructions here (https://github.com/r0bbar/siglab/blob/master/siglab_py/README.backtest_core.md)


Why siglab_py backtest_core.py?
+ Clean separation between strategy file (small nimble) and back test common logic such as replaying historical market data/signals (That’s what they all do), unrealised pnl estimation, entry/TP/SL. Thus, Reflection and Lambdas.

+ Forward Bias (No Crystal Balls!): backtest_core.py makes it easy to avoid forward bias which is a major source of mess up’s in strategy research. Simply use lo_row_tm1, hi_row_tm1, and current row’s open (not close, high, low)!

+ Out of the box TP, SL, Trailing stops Trigger. Your responsibility is configure key TP/SL related parameters:
        tp_min_percent
        tp_max_percent
        sl_percent_trailing
        sl_hard_percent

+ And if you so choose, more dynamic behavior, whether based on market conditions, or state of your open trade, can be modeled in these lambdas:
        sl_adj
        trailing_stop_threshold_eval
        pnl_eval
        tp_eval
    Otherwise, they can be left empty, in which case default implementation is applicable.

+ Out of the box pnl evaluation: allow_entry_final set entry price. Have a look at generic_pnl_eval how we estimate exit prices.

+ Pnl estimation errors: backtest_core.py minimize errors in pnl estimation out of the box. Very frequently, traders use candles close to mark pnl. When you have tall candles or if you’re trading lower time frames, that's very misleading.

+ Do it the same way back tests vs live

Historical candles retrieval and signals calculations done in market_data_util [**fetch_candles**](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/market_data_util.py) and [analytic_util.**compute_candles_stats**](https://github.com/r0bbar/siglab/blob/master/siglab_py/util/analytic_util.py) respectively. They are well packaged as simple, stateless functions. You can use them in your live trading, exactly how you did it in back tests. [**strategy_executor.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py) also is provided out of the box: it’s for live trading, strategy lambda used in back tests can be specified (almost) exactly in live trading. 
Out-of-box reference implementation of live algo: [**strategy_executor.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py) (Uses Example 2.1 MACDRSICrosses15mTCStrategy - this is not Equity Curve 2.2 however). If you’re trading crypto and exchanges you trade are supported by CCXT library, you’re 90% ready to go and trade it live (Config changes, key/secrets…etc).


## 4. Under [**algo**](https://github.com/r0bbar/siglab/tree/master/siglab_py/algo)

+ [**strategy_base.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_base.py)
Your strategy should subclass from StrategyBase, it's got default Lambdas which control entries, TP/SL, order notional adjustments, trailing stop tightening ...etc

+ [**strategy_executor.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_executor.py)
This is the core live algo engine: It loads strategy you specify from command line argument and execute them.

'--target_strategy_name' is your strategy file, containing the lambdas controlling entry, TP/SL logic. Reflection isn't best friend to fastest execution, it is however design intent to allow maximum, maintainable, back-test to live correspondence.


+ [**one_shot_strategy.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/one_shot_strategy.py)
This is the industrailized of [**tp_algo.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/tp_algo.py), which is primarily for manual trades: You decides on entry, and from command line arguments specify TP/SL targets. OneShotStrategy will do the rest.

+ [**macd_crosses_targets_from_level_15m_tc_strategy.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/macd_crosses_targets_from_level_15m_tc_strategy.py)
This is the live version of Example 1 from [backtest_core doc](https://docs.google.com/document/d/1H75O-OhPzHAzVPeFSm7DDjXEaqzvVZFnAcYM48-QZNo)

+ [**orderhist_cache_viewer**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/orderhist_cache_viewer.ipynb) - Post-trade analysis: Everything from slippages, pnl distribution (before/after fees), pnl curve, fees distribution (taker -vs- maker), hitratio, drawdowns, Sharpe/Sortino ratio’s… etc.

+ [**strategy_master.py**](https://github.com/r0bbar/siglab/blob/master/siglab_py/algo/strategy_master.py)
If you are running multiple strategy_executor instances, use strategy_master as your strategies dashboard (Just tail the log file), strategies snapshots listed there in tabular format. It'd also dispatch notifications upon changes in strategies statuses.
