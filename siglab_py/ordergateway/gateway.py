# type: ignore
import sys
import traceback
import os
import random
from dotenv import load_dotenv
from enum import Enum
import argparse
import time
from datetime import datetime, timedelta
from typing import List, Dict, Union, Any, Optional, Tuple
import hashlib
from collections import deque
import logging
import json
import uuid
from io import StringIO
import re
from re import Pattern
from redis import StrictRedis
import asyncio
from pprint import pformat
from importlib.metadata import version as package_version

import ccxt.pro as ccxtpro
from ccxt.base.errors import OrderNotFound, NotSupported, NullResponse

from siglab_py.util.retry_util import retry
from siglab_py.util.simple_str import classify_ticker
from siglab_py.util.aws_util import AwsKmsUtil
from siglab_py.exchanges.any_exchange import AnyExchange
from siglab_py.util.market_data_util import async_instantiate_exchange
from siglab_py.ordergateway.client import Order, DivisiblePosition
from siglab_py.constants import LogLevel
from siglab_py.util.notification_util import dispatch_notification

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
    set PYTHONPATH=%PYTHONPATH%;D:\dev\siglab\siglab_py
    python gateway.py --gateway_id hyperliquid_01 --default_type linear --rate_limit_ms 100 --encrypt_decrypt_with_aws_kms Y --aws_kms_key_id xxx --apikey xxx --secret xxxx --verbose N --notification_info_url=https://hooks.slack.com/services/xxx --notification_critical_url=https://hooks.slack.com/services/xxx --notification_alert_url=https://hooks.slack.com/services/xxx

    --default_type defaults to linear
    --default_sub_type defaults to None (Depends on your exchange/broker, if they requires this)
    --rate_limit_ms defaults to 100
    --encrypt_decrypt_with_aws_kms If you encrypt apikey and secret using AMS KMS, then set to Y. If apikey and secret in unencrypted plain text, set to N.
	--passphrase is optional, this depends on the exchange.
    --verbose logging verbosity, Y or N (default)
    --gateway_id contains two parts separated by underscore. Gateway.py will parse 'hyperliquid_01' into two parts: 'hyperliquid' (Exchange name) and '01' (Use this for your sub account ID). Exchange name need be spelt exactly. Please have a look at market_data_util async_instantiate_exchange.
    --notification_info_url, --notification_critical_url and --notification_alert_url are if you want gateway to dispatch notification on events.
    --order_amount_randomize_max_pct adds small variance to sliced order amount (Default max 10% on sliced amount) to cover your track in order executions, this is useful especially when executing bigger orders during quieter hours.
    
    --notification_info_url/notification_critical_url/notification_alert_url: If configured gateway will dispatch notifications to Discord
    --privacy_first: Y (default) or N. If set to Y, Discord notification will mask dollar amounts, only bps and percentages will be included in notifications. One exception is OrderNotFound error notification: It's a particularly important notification if execution failed and you're unsure if order actually executed or there's a genuine gap between expectation and actual position where trader need to respond.

    Any complex json that's not easy to feed thru command line args?
            For example, Lighter DEX exchange instantiation specification.
                        {
                            "exchange_specific_options" :  {
                                "apiKeyIndex": 0,
                                "accountIndex": 123456,
                                "libraryPath": "C:/lighter/lighter-signer-windows-amd64.dll"
                        }

            Define them in '--params_config_file'.

    Another example:
        python gateway.py --gateway_id hyperliquid_01 --default_type linear --rate_limit_ms 100 --notification_info_url=https://hooks.slack.com/services/xxx --notification_critical_url=https://hooks.slack.com/services/yyy --notification_alert_url=https://hooks.slack.com/services/zzz

    gateway.py takes outgoing orders from redis and publish executions back to redis when done. Redis configuration in param['mds']['redis']. Start redis before starting gateway.py.

This script is pypy compatible:
    pypy gateway.py --gateway_id bybit_01 --default_type linear --rate_limit_ms 100

In above example, $GATEWAY_ID$ is 'bybit_01'.

You should place .env.$GATEWAY_ID$ in same folder as gateway.py. Formmat should be.
    ENCRYPT_DECRYPT_WITH_AWS_KMS=Y
    AWS_KMS_KEY_ID=xxx
    APIKEY=xxx
    SECRET=xxx
    PASSPHRASE=xxx

If ENCRYPT_DECRYPT_WITH_AWS_KMS set to N, APIKEY, SECRET and PASSPHRASE in un-encrypted format(Bad idea in general but if you want to quickly test things out).
If ENCRYPT_DECRYPT_WITH_AWS_KMS set to Y, APIKEY, SECRET and PASSPHRASE are decrypted using AWS KMS (You can use 'encrypt_keys_util.py' to encrypt your credentials)

Optionally, credentials can be passed in as command line arguments, which will override credentials from .env
    python gateway.py --gateway_id bybit_01 --default_type linear --rate_limit_ms 100 --encrypt_decrypt_with_aws_kms Y --aws_kms_key_id xxx --apikey xxx --secret xxx --passphrase xxx

Please lookup 'defaultType' (Whether you're trading spot? Or perpectuals) via ccxt library. It's generally under exchange's method 'describe'. Looks under 'options' tag, look for 'defaultType'.
'Perpetual contracts' are generally referred to as 'linear' or 'swap'.

Examples,
    binance spot, future, margin, delivery, option https://github.com/ccxt/ccxt/blob/master/python/ccxt/binance.py#L1298
    Deribit spot, swap, future https://github.com/ccxt/ccxt/blob/master/python/ccxt/deribit.py#L360
    bybit supports spot, linear, inverse, futures https://github.com/ccxt/ccxt/blob/master/python/ccxt/bybit.py#L1041
    okx supports funding, spot, margin, future, swap, option https://github.com/ccxt/ccxt/blob/master/python/ccxt/okx.py#L1144
    hyperliquid swap only https://github.com/ccxt/ccxt/blob/master/python/ccxt/hyperliquid.py#L225

To add exchange, extend "instantiate_exchange".

To debug from vscode, launch.json:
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
                    "--gateway_id", "bybit_01",
                    "--default_type", "linear",
                    "--rate_limit_ms", "100",

                    "--encrypt_decrypt_with_aws_kms", "N",
                    "--aws_kms_key_id", "",
                    "--apikey", "xxx",
                    "--secret", "xxx",
                    "--passphrase", "xxx",
                    "--verbose", "N",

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

    gateway.py takes orders from redis. Strategies should publish orders under topic specified under param['incoming_orders_topic_regex'].

    Expected order format:
        [
            {
                "ticker": "SUSHI/USDT:USDT",
                "side": "sell",
                "amount": 10,
                "order_type": "limit",
                "leg_room_bps": 5,
                "slices": 5,
                "wait_fill_threshold_ms": 5000,
                "executions": {},
                "filled_amount": 0,
                "average_cost": 0
            }
        ]

    After executions, gateway.py publish back to redis under topic param['executions_publish_topic'].

    Format:
        [
            {
                "ticker": "SUSHI/USDT:USDT",
                "side": "sell",
                "amount": 10,
                "order_type": "limit",
                "leg_room_bps": 5,
                "slices": 5,
                "wait_fill_threshold_ms": 5000,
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
                    "filled_amount": 10,    <-- aggregates computed by gateway.py
                    "average_cost": 0.88979 <-- aggregates computed by gateway.py
                }
                    
                ... more executions ...
        ]
'''
class LogLevel(Enum):
    CRITICAL = 50
    ERROR = 40
    WARNING = 30
    INFO = 20
    DEBUG = 10
    NOTSET = 0

param : Dict = {
    'gateway_id' : '---',
    'dry_run' : False,

    "incoming_orders_topic_regex" : r"ordergateway_pending_orders_$GATEWAY_ID$", 
    "executions_publish_topic" : r"ordergateway_executions_$GATEWAY_ID$",

    "default_fees_ccy" : None,
    "order_amount_randomize_max_pct" : 0,
    "loop_freq_ms" : 500, # reduce this if you need trade faster
    "loops_random_delay_multiplier" : 1, # Add randomness to time between slices are sent off. Set to 1 if no random delay needed.
    "wait_fill_threshold_ms" : 5000,

    'current_filename' : current_filename,
    'current_dir' : parent_dir,
    'startup_scripts_dir_path' : None,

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
            "gateway_hb_topic" : "gateway_hb_$GATEWAY_ID$"
        },
        'redis' : {
            'host' : 'localhost',
            'port' : 6379,
            'db' : 0,
            'ttl_ms' : 1000*60*15, # 15 min?

            'gateway_hb_ttl_ms' : 1000*30 # 30 sec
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

DUMMY_EXECUTION : Dict[str, Any] = {
    "clientOrderId": None,
    "timestamp": None,
    "datetime": None,
    "symbol": None,
    "type": None,
    "side": None,
    "price": None,
    "average": None,
    "cost": None,
    "amount": None,
    "filled": None,
    "remaining": None,
    "status": "closed",
    "fee": {
        "cost": None,
        "currency": "USDT"
    },
    "trades": [],
    "reduceOnly": False,
    "fees": [
        {
            "cost": 0,
            "currency": "USDT"
        }
    ],
    "multiplier": None
}

def log(message : str, log_level : LogLevel = LogLevel.INFO):
    if log_level.value<LogLevel.WARNING.value:
        logger.info(f"{datetime.now()} {message}")

    elif log_level.value==LogLevel.WARNING.value:
        logger.warning(f"{datetime.now()} {message}")

    elif log_level.value==LogLevel.ERROR.value:
        logger.error(f"{datetime.now()} {message}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--env", help="Environment: dev, prod (default).", default='prod')
    parser.add_argument("--startup_scripts_dir_path", help="where you put your bat/sh startup files? Default: startup_scripts_dir_path={parent_dir}\\bat", default=startup_scripts_dir_path)
    parser.add_argument("--params_config_file", help="Put more complex config here (One's thats not easy to feed thru command line args). Default: None", default=None)

    parser.add_argument("--gateway_id", help="gateway_id: Where are you sending your order?", default=None)
    parser.add_argument("--dry_run", help="Y or N (default, for testing). If Y, orders won't be dispatched to exchange, gateway will fake reply.", default='N')
    parser.add_argument("--default_type", help="default_type: spot, linear, inverse, futures ...etc", default='linear')
    parser.add_argument("--default_sub_type", help="default_sub_type", default=None)
    parser.add_argument("--rate_limit_ms", help="rate_limit_ms: Check your exchange rules", default=100)

    parser.add_argument("--default_max_slippage_bps", help="Default max slippage in bps when sending market orders. Default 100 bps.", default=100)
    parser.add_argument("--default_fees_ccy", help="If you're trading crypto, CEX fees USDT, DEX fees USDC in many cases. Default None, in which case gateway won't aggregatge fees from executions for you.", default=None)
    parser.add_argument("--order_amount_randomize_max_pct", help="Randomize order amount to hide your track? This is max percentage variance applied on sliced amount (not entire order amount)", default=10)
    parser.add_argument("--loop_freq_ms", help="Loop delays. Reduce this if you want to trade faster.", default=500)
    parser.add_argument("--wait_fill_threshold_ms", help="Wait for fills for how long?", default=5000)

    parser.add_argument("--encrypt_decrypt_with_aws_kms", help="Y or N. If encrypt_decrypt_with_aws_kms=N, pass in apikey, secret and passphrase unencrypted (Not recommended, for testing only). If Y, they will be decrypted using AMS KMS key.", default='N')
    parser.add_argument("--aws_kms_key_id", help="AWS KMS key ID", default=None)
    parser.add_argument("--apikey", help="Exchange apikey", default=None)
    parser.add_argument("--secret", help="Exchange secret", default=None)
    parser.add_argument("--passphrase", help="Exchange passphrase", default=None)
    parser.add_argument("--verbose", help="logging verbosity, Y or N (default).", default='N')

    parser.add_argument("--fees_from_trades", help="Y or N (default). If set to Y, fees aggregated from trades (as supposed to orders)", default='N')

    parser.add_argument("--privacy_first", help="Y (default) or N. If set to True, notional, position size and pnl in $ will be excluded from notifications.", default='Y')

    parser.add_argument("--pass_aiohttp_session", help=" Set to True, if you run on Windows, and error after exchange instantiate but first CCXT calls such as load_markets: aiodns.error.DNSError: (11, 'Could not contact DNS servers'). Y or N (default).", default='N')

    parser.add_argument("--notification_info_url", help="Webhook url for INFO", default=None)
    parser.add_argument("--notification_critical_url", help="Webhook url for CRITICAL", default=None)
    parser.add_argument("--notification_alert_url", help="Webhook url for ALERT", default=None)

    args = parser.parse_args()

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

    param['gateway_id'] = args.gateway_id

    if args.dry_run:
        if args.dry_run=='Y':
            param['dry_run'] = True
        else:
            param['dry_run'] = False
    else:
        param['dry_run'] = False

    param['default_type'] = args.default_type
    param['default_sub_type'] = args.default_sub_type
    param['rate_limit_ms'] = int(args.rate_limit_ms)

    param['default_max_slippage_bps'] = int(args.default_max_slippage_bps)
    param['default_fees_ccy'] = args.default_fees_ccy
    param['order_amount_randomize_max_pct'] = float(args.order_amount_randomize_max_pct)
    param['loop_freq_ms'] = int(args.loop_freq_ms)
    param['wait_fill_threshold_ms'] = int(args.wait_fill_threshold_ms)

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

    if args.fees_from_trades:
        if args.fees_from_trades=='Y':
            param['fees_from_trades'] = True
        else:
            param['fees_from_trades'] = False
    else:
        param['fees_from_trades'] = False

    if args.privacy_first:
        if args.privacy_first=='Y':
            param['privacy_first'] = True
        else:
            param['privacy_first'] = False
    else:
        param['privacy_first'] = True

    if args.pass_aiohttp_session:
        if args.pass_aiohttp_session=='Y':
            param['pass_aiohttp_session'] = True
        else:
            param['pass_aiohttp_session'] = False
    else:
        param['pass_aiohttp_session'] = False

    param['notification']['notification']['info']['webhook_url'] = args.notification_info_url
    param['notification']['notification']['critical']['webhook_url'] = args.notification_critical_url
    param['notification']['notification']['alert']['webhook_url'] = args.notification_alert_url

    param['notification']['footer'] = f"From {param['current_filename']} {param['gateway_id']}"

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

async def watch_orders_task(
    exchange : AnyExchange,
    executions : Dict[str, Dict[str, Any]]
):
    while True:
        try:
            order_updates = await exchange.watch_orders()
            for order_update in order_updates:
                order_id = order_update['id']
                executions[order_id] = order_update

            log(f"order updates: {json.dumps(order_updates, indent=4)}", log_level=LogLevel.INFO)
        except Exception as loop_err:
            print(f"watch_orders_task error: {loop_err} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}")
        
        await asyncio.sleep(param['loop_freq_ms']/1000)

async def send_heartbeat(exchange):
    if not exchange.clients:
        log(f'Please check https://github.com/ccxt/ccxt/blob/master/python/ccxt/pro/{exchange.name}, exchange.clients empty?')
        return

    await asyncio.sleep(10)

    while True:
        try:
            first_ws_url = next(iter(exchange.clients))
            client = exchange.clients[first_ws_url]
            if exchange.ping:
                message = exchange.ping(client)
                await client.send(message)
                log('Heartbeat sent')
            else:
                log(f'Please check https://github.com/ccxt/ccxt/blob/master/python/ccxt/pro/{exchange.name} if ping was implemented')
        
        except Exception as hb_error:
            log(f'Failed to send heartbeat: {hb_error} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}')
        finally:
            await asyncio.sleep(20)

async def execute_one_position(
    exchange : AnyExchange,
    position : DivisiblePosition,
    param : Dict,
    executions : Dict[str, Dict[str, Any]],
    notification_params : Dict[str, Any]
):
    try:
        uid = position.uid
        log(f"execute_one_position processing uid {uid}")

        await exchange.load_markets() # in case ticker change after gateway startup

        market : Dict[str, Any] = exchange.markets[position.ticker] if position.ticker in exchange.markets else None
        if not market:
            raise ValueError(f"Market not found for {position.ticker} under {exchange.name}")

        min_amount = float(market['limits']['amount']['min']) if market['limits']['amount']['min'] else 0 # This is in number of contracts. Example, for OKX: BTC/USDT:USDT, this is 0.01 contract.
        multiplier = float(market['contractSize']) if 'contractSize' in market and market['contractSize'] else 1
        position.multiplier = multiplier # Example, for OKX: BTC/USDT:USDT one contract = 0.01 BTC, 'contractSize' = 0.01
        min_amount_base_ccy = float(min_amount * multiplier) # Example above, 100 contracts = 1 BTC 

        order_amount_randomize_max_pct : float = param['order_amount_randomize_max_pct']

        log(f"uid: {uid}, {position.ticker} min_amount: {min_amount}, min_amount_base_ccy: {min_amount_base_ccy}, multiplier: {multiplier}, order_amount_randomize_max_pct: {order_amount_randomize_max_pct}") 

        slices : List[Order] = position.to_slices()

        # Residual handling in last slice
        if len(slices)>1:
            last_slice = slices[-1]
            if last_slice.amount/multiplier>min_amount:
                last_slice_rounded_amount = float(exchange.amount_to_precision(position.ticker, last_slice.amount/multiplier)) # After divided by multiplier, rounded_slice_amount_in_base_ccy in number of contracts actually (Not in base ccy).
                if last_slice_rounded_amount<=min_amount:
                    slices.pop()
                    slices[-1].amount += last_slice.amount

                    log(f"{position.ticker} Last slice residual smaller than min_amount. Amount is added to prev slice instead. last_slice_amount: {last_slice.amount/multiplier}, last_slice_rounded_amount: {last_slice_rounded_amount}") 
        
        @retry(num_attempts=5, pause_between_retries_ms=3000)
        async def _fetch_order(
            order_id : str, 
            ticker : str,
            exchange : AnyExchange,
        ):
            order_update = await exchange.fetch_order(order_id, ticker)
            return order_update

        @retry(num_attempts=3, pause_between_retries_ms=3000)
        async def _fetch_order_book(
            ticker : str,
            exchange : AnyExchange,
        ):
            orderbook = await exchange.fetch_order_book(symbol=ticker, limit=5)
            asks = [ ask[0] for ask in orderbook['asks'] ]
            best_ask = min(asks)
            bids = [ bid[0] for bid in orderbook['bids'] ]
            best_bid = max(bids)
            mid = (best_bid + best_ask)/2
            return {
                'ob' : orderbook,
                'best_ask' : best_ask,
                'best_bid' : best_bid,
                'mid' : mid
            }
        
        async def _fetch_position(
            exchange : AnyExchange, 
            ticker : str,
            ticker_class : str,
            multiplier : float
        ) -> Dict[str, Union[float, None]]:
            if ticker_class!='spot':
                updated_position = None
                try:
                    updated_position = await exchange.fetch_position(symbol=ticker)
                except (NotSupported, NullResponse):
                    positions_from_exchange = await exchange.fetch_positions()
                    if positions_from_exchange:
                        updated_position = [ pos for pos in positions_from_exchange if pos['symbol']==ticker ]
                        if updated_position:
                            updated_position = updated_position[-1]
                amount = (updated_position['contracts'] if updated_position else 0)  # Already in number of contracts (Not in base ccy).
                amount = amount if amount else 0
                amount_base_ccy = float(amount * multiplier)
                    
            else:
                balances = await exchange.fetch_balance()
                base_ccy : str = ticker.split("/")[0]
                amount_base_ccy = balances[base_ccy]['total'] if base_ccy in balances else 0
                updated_position = None

            return {
                'amount_base_ccy' : amount_base_ccy,
                'updated_position' : updated_position
            }
        
        async def _wait_for_slice_completion(
            exchange : AnyExchange, 
            ticker : str,
            ticker_class : str,
            multiplier : float,
            expected_amount_base_ccy,

            max_retry : int = 60,
            sleep_between_retries_sec : int = 1
        ) -> Tuple[bool, Optional[Dict[str, Any]]]:
            '''
            Poll exchange position until it matches expected_amount_base_ccy (i.e. slice was executed), or max_retry attempts exhausted.

            Returns (True, last known position snapshot) if matched, else (False, last known position snapshot).
            Last known position snapshot is None only if every fetch_position attempt failed.
            '''
            i : int = 0
            res : Optional[Dict[str, Any]] = None
            expected_amount_base_ccy = float(expected_amount_base_ccy)
            while i<max_retry:
                i += 1
                try:
                    _res = await _fetch_position(exchange=exchange, ticker=ticker, ticker_class=ticker_class, multiplier=multiplier)
                    if _res:
                        res = _res
                        current_amount_base_ccy : float = float(res['amount_base_ccy'] or 0)
                        # Both sides are floats (contracts * multiplier), so exact equality is not reliable. Use a tight relative tolerance.
                        tolerance : float = max(abs(expected_amount_base_ccy) * 1e-9, 1e-12)
                        if abs(current_amount_base_ccy - expected_amount_base_ccy)<=tolerance:
                            return (True, res)

                        log(f"{ticker} position not yet at expected amount. attempt: {i}/{max_retry}, current_amount_base_ccy: {current_amount_base_ccy}, expected_amount_base_ccy: {expected_amount_base_ccy}")

                except Exception as fetch_position_err:
                    print(f"fetch_position_err: {str(fetch_position_err)}")

                if i<max_retry:
                    await asyncio.sleep(sleep_between_retries_sec)

            return (False, res)
            
        ticker_class : str = classify_ticker(position.ticker)

        randomized_order_amount : float = 0
        last_randomized_order_amount : float = 0
        apply_last_randomized_amount : bool = False # False: Apply new variance, True: Apply -1 * last_randomized_order_amount
        i = 0
        last_slice_i = len(slices)-1
        for slice in slices:
            try:
                log(f"{position.ticker} sending slice# {i}")

                dt_now : datetime = datetime.now()

                if len(slices)>1:
                    if not apply_last_randomized_amount and i<len(slices):
                        randomized_order_amount = slice.amount * (order_amount_randomize_max_pct * random.uniform(-1, 1)) /100
                        last_randomized_order_amount = randomized_order_amount
                        
                    else:
                        randomized_order_amount = -1 * last_randomized_order_amount # Apply the opposite of last slice's variance
                        last_randomized_order_amount = 0 # If # slices == 5, last slice don't apply random amount, so reset last_randomized_order_amount to zero.
                
                slice_amount_in_base_ccy : float = slice.amount + randomized_order_amount

                apply_last_randomized_amount = not apply_last_randomized_amount
                    
                rounded_slice_amount_in_base_ccy = slice_amount_in_base_ccy / multiplier # After divided by multiplier, rounded_slice_amount_in_base_ccy in number of contracts actually (Not in base ccy).
                if rounded_slice_amount_in_base_ccy>min_amount:
                    _rounded_slice_amount_in_base_ccy = float(exchange.amount_to_precision(position.ticker, rounded_slice_amount_in_base_ccy))
                else:
                    # Order amount < min_amount will be rejected by exchange. Deliberate design to just set order amount to min_amount for simplicity sake.
                    log(f"order amount < min_amount will be rejected by exchange. Deliberate design to just set order amount to min_amount for simplicity sake. slice_amount_in_base_ccy: {slice_amount_in_base_ccy}, multiplier: {multiplier}. rounded_slice_amount_in_base_ccy: {rounded_slice_amount_in_base_ccy}, min_amount: {min_amount}")
                    _rounded_slice_amount_in_base_ccy = min_amount
                    # raise Exception(f"Order amount < min_amount will be rejected by exchange. slice_amount_in_base_ccy: {slice_amount_in_base_ccy}, multiplier: {multiplier}. rounded_slice_amount_in_base_ccy: {rounded_slice_amount_in_base_ccy}, min_amount: {min_amount}")
                
                res = await _fetch_position(exchange, position.ticker, ticker_class, multiplier)
                current_amount_base_ccy = res['amount_base_ccy'] # Current position before i-th slice dispatched
                updated_position = res['updated_position']

                if position.reduce_only and position.expected_pos_after_execution==0:
                    # Ensure clean position closure
                    remaining_amount_base_ccy = current_amount_base_ccy
                    remaining_amount = remaining_amount_base_ccy/multiplier # For perps, this is in # contracts.
                
                    if i==last_slice_i-1:
                        # If next slice is last slice ...
                        if (remaining_amount_base_ccy - _rounded_slice_amount_in_base_ccy*multiplier)<=min_amount_base_ccy:
                            # If next slice (i.e. last slice) amount less than min_amount_base_ccy, just finish it (include last slice amount) this slice
                            _rounded_slice_amount_in_base_ccy = remaining_amount

                    elif i==last_slice_i:
                        # if reduce_only and this is last slice, close the position entirely 
                        _rounded_slice_amount_in_base_ccy = remaining_amount

                rounded_slice_amount_in_base_ccy = _rounded_slice_amount_in_base_ccy

                log(f"{position.ticker} multiplier: {multiplier}, slice_amount_in_base_ccy: {slice_amount_in_base_ccy}, rounded_slice_amount_in_base_ccy: {rounded_slice_amount_in_base_ccy}") 

                # create_order expects 'amount' in number of contracts (For perpetual trading), not number in base_ccy. 
                rounded_slice_amount_in_base_ccy = float(rounded_slice_amount_in_base_ccy) if rounded_slice_amount_in_base_ccy else 0
                rounded_slice_amount_in_base_ccy = rounded_slice_amount_in_base_ccy if rounded_slice_amount_in_base_ccy>min_amount else min_amount

                # Expected/target position (in base ccy, not # contracts) if slice executed successfully/fully.
                if not position.reduce_only:
                    target_amount_base_ccy = current_amount_base_ccy + rounded_slice_amount_in_base_ccy*multiplier 
                else:
                    target_amount_base_ccy = current_amount_base_ccy - rounded_slice_amount_in_base_ccy*multiplier # Given current_amount_base_ccy always positive number (even for shorts), for unwinds, it's reducing the target: Thus minus.
                log(f"side: {position.side}, current_amount_base_ccy: {current_amount_base_ccy} (Current position in base ccy), target_amount_base_ccy: {target_amount_base_ccy} (This is expected position size in base ccy, after current slice executed. It's always >0, even for shorts.)")

                if rounded_slice_amount_in_base_ccy==0:
                    log(f"{position.ticker} Slice amount rounded to zero?! slice amount before rounding: {slice.amount}") 
                    continue
                
                ob_res = await _fetch_order_book(position.ticker, exchange) 
                best_ask = ob_res['best_ask']
                best_bid = ob_res['best_bid']
                mid = ob_res['mid']
                if position.side=='buy':
                    limit_price : float = best_ask * (1 + position.leg_room_bps/10000)
                else:
                    limit_price : float = best_bid * (1 - position.leg_room_bps/10000)

                # Enforce position.max_slippage_from_ref_price_bps, this logic is for Entries only. Also first/subsequent slices different handling.
                if not position.reduce_only: 
                    if (
                        (
                            position.max_slippage_from_ref_price_bps 
                            or (position.instructions and 'better_than_ref' in position.instructions)
                        ) 
                        and position.ref_price
                    ):
                        if position.side=='buy':
                            price_cap = position.ref_price
                            if position.max_slippage_from_ref_price_bps:
                                price_cap = price_cap * (1 + position.max_slippage_from_ref_price_bps/10000)
                            
                            start_wait_ts = int(time.time() * 1000)
                            while best_ask > price_cap: # If price already moved up, don't chase long trade
                                await asyncio.sleep(max(0.2, param['loop_freq_ms']/1000))
                                ob_res = await _fetch_order_book(position.ticker, exchange) 
                                best_ask = ob_res['best_ask']
                                log(f"#slippage_check best_ask {best_ask} > price_cap {price_cap}, wait some more ...")
                                if int(time.time() * 1000)-start_wait_ts > position.wait_fill_threshold_ms:
                                    price_cap_check_msg = f"#slippage_check side: {position.side}, best_ask: {best_ask}, ref_price: {position.ref_price}, price_cap: {price_cap}, max_slippage_from_ref_price_bps: {position.max_slippage_from_ref_price_bps}"
                                    if i==0:
                                        # If you raise on first slice, no subsequent slices will be executed. Ball back to strategy_executor.
                                        raise Exception(f"{price_cap_check_msg}. ENTRY aborted.")
                                    else:
                                        # For subsequent slices, this is on best-effort basis.
                                        log(f"{price_cap_check_msg}. ENTRY proceeds, wait no further.")
                                        break

                        else:
                            price_cap = position.ref_price
                            if position.max_slippage_from_ref_price_bps:
                                price_cap = price_cap * (1 - position.max_slippage_from_ref_price_bps/10000)
                            
                            start_wait_ts = int(time.time() * 1000)
                            while best_bid < price_cap: # If price already moved down, don't chase short trade
                                await asyncio.sleep(max(0.2, param['loop_freq_ms']/1000))
                                ob_res = await _fetch_order_book(position.ticker, exchange) 
                                best_bid = ob_res['best_bid']
                                log(f"#slippage_check best_bid {best_bid} < price_cap {price_cap}, wait some more ...")
                                if int(time.time() * 1000)-start_wait_ts > position.wait_fill_threshold_ms:
                                    price_cap_check_msg = f"#slippage_check side: {position.side}, best_bid: {best_bid}, ref_price: {position.ref_price}, price_cap: {price_cap}, max_slippage_from_ref_price_bps: {position.max_slippage_from_ref_price_bps}"
                                    if i==0:
                                        # if you raise on first slice, no subsequent slices will be executed. Ball back to strategy_executor.
                                        raise Exception(f"{price_cap_check_msg}. ENTRY aborted.")
                                    else:
                                        # For subsequent slices, this is on best-effort basis.
                                        log(f"{price_cap_check_msg}. ENTRY proceeds, wait no further.")
                                        break
                            
                rounded_limit_price : float = exchange.price_to_precision(position.ticker, limit_price)
                rounded_limit_price = float(rounded_limit_price)
                
                order_params = { 'reduceOnly': slice.reduce_only }
                if position.non_unified_params:
                    # Sometimes client side not passing in non_unified_params!
                    order_params = order_params | position.non_unified_params
                log(f"order_params: {json.dumps(order_params, indent=4)}", log_level=LogLevel.INFO)

                if position.order_type=='limit':
                    if position.leg_room_bps>0:
                        log(
                            f"{position.side} {rounded_slice_amount_in_base_ccy} {position.ticker}. Limit order to be sent as 'taker' order. leg_room_bps: {position.leg_room_bps}. By convention, leg_room_bps more positive means you want your order to get filled more aggressively. To post limit orders, leg_room_bps should be negative.",
                            log_level=LogLevel.WARNING
                            )

                    if not param['dry_run']:
                        executed_order = await exchange.create_order(
                            symbol = position.ticker,
                            type = position.order_type,
                            amount = rounded_slice_amount_in_base_ccy, # For perpetual trading, 'amount' is in number of contracts, not in base_ccy.
                            price = rounded_limit_price,
                            side = position.side,
                            params = order_params
                        )
                    else:
                        executed_order = DUMMY_EXECUTION.copy()
                        executed_order['clientOrderId'] = str(uuid.uuid4())
                        executed_order['timestamp'] = dt_now.timestamp()
                        executed_order['datetime'] = dt_now
                        executed_order['symbol'] = position.ticker
                        executed_order['type'] = position.order_type
                        executed_order['side'] = position.side
                        executed_order['price'] = rounded_limit_price
                        executed_order['average'] = rounded_limit_price
                        executed_order['cost'] = 0
                        executed_order['amount'] = rounded_slice_amount_in_base_ccy
                        executed_order['filled'] = rounded_slice_amount_in_base_ccy
                        executed_order['remaining'] = 0
                        executed_order['status'] = 'closed'
                        executed_order['multiplier'] = position.multiplier

                else:
                    if not param['dry_run']:
                        executed_order = await exchange.create_order(
                            symbol = position.ticker,
                            type = position.order_type,
                            amount = rounded_slice_amount_in_base_ccy,  # For perpetual trading, 'amount' is in number of contracts, not in base_ccy.
                            price = rounded_limit_price, # Even for market orders, still pass price. Some exchanges may require this.
                            side = position.side,
                            params = order_params
                        )
                    else:
                        executed_order = DUMMY_EXECUTION.copy()
                        executed_order['clientOrderId'] = str(uuid.uuid4())
                        executed_order['timestamp'] = dt_now.timestamp()
                        executed_order['datetime'] = dt_now
                        executed_order['symbol'] = position.ticker
                        executed_order['type'] = position.order_type
                        executed_order['side'] = position.side
                        executed_order['price'] = rounded_limit_price
                        executed_order['average'] = rounded_limit_price
                        executed_order['cost'] = 0
                        executed_order['amount'] = rounded_slice_amount_in_base_ccy
                        executed_order['filled'] = rounded_slice_amount_in_base_ccy
                        executed_order['remaining'] = 0
                        executed_order['status'] = 'closed'
                        executed_order['multiplier'] = position.multiplier

                executed_order['slice_id'] = i

                '''
                Format of executed_order:
                    executed_order
                    {'info': {'clOrdId': 'xxx', 'ordId': '2245241151525347328', 'sCode': '0', 'sMsg': 'Order placed', 'tag': 'xxx', 'ts': '1739415800635'}, 'id': '2245241151525347328', 'clientOrderId': 'xxx', 'timestamp': None, 'datetime': None, 'lastTradeTimestamp': None, 'lastUpdateTimestamp': None, 'symbol': 'SUSHI/USDT:USDT', 'type': 'limit', 'timeInForce': None, 'postOnly': None, 'side': 'buy', 'price': None, 'stopLossPrice': None, 'takeProfitPrice': None, 'triggerPrice': None, 'average': None, 'cost': None, 'amount': None, 'filled': None, 'remaining': None, 'status': None, 'fee': None, 'trades': [], 'reduceOnly': False, 'fees': [], 'stopPrice': None}
                    special variables:
                    function variables:
                    'info': {'clOrdId': 'xxx', 'ordId': '2245241151525347328', 'sCode': '0', 'sMsg': 'Order placed', 'tag': 'xxx', 'ts': '1739415800635'}
                    'id': '2245241151525347328'
                    'clientOrderId': 'xxx'
                    'timestamp': None
                    'datetime': None
                    'lastTradeTimestamp': None
                    'lastUpdateTimestamp': None
                    'symbol': 'SUSHI/USDT:USDT'
                    'type': 'limit'
                    'timeInForce': None
                    'postOnly': None
                    'side': 'buy'
                    'price': None
                    'stopLossPrice': None
                    'takeProfitPrice': None
                    'triggerPrice': None
                    'average': None
                    'cost': None
                    'amount': None
                    'filled': None
                    'remaining': None
                    'status': None
                    'fee': None
                    'trades': []
                    'reduceOnly': False
                    'fees': []
                    'stopPrice': None
                '''
                order_id = executed_order['id']
                order_status = executed_order['status']
                filled_amount = executed_order['filled']
                remaining_amount = executed_order['remaining']
                executed_order['multiplier'] = multiplier
                position.append_execution(order_id, executed_order)

                log(f"Order dispatched: {order_id}. status: {order_status}, filled_amount: {filled_amount}, remaining_amount: {remaining_amount}")

                if order_status in [ 'canceled', 'cancelled' ]:
                    raise Exception(f"Order {order_id} cancelled by exchange. gateway NOT re-sending slice. Please check log for more detail on why exchange cancelled your order?!")

                if not order_status or order_status!='closed':
                    wait_threshold_sec = int(position.wait_fill_threshold_ms / 1000)
                    
                    start_time = time.time()
                    elapsed_sec = time.time() - start_time
                    while (
                                (not order_status or order_status!='closed') 
                                and (elapsed_sec < wait_threshold_sec) # What if update never comes?
                            ):
                        order_update = None
                        if order_id in executions:
                            order_update = executions[order_id]
                        
                        if order_update:
                            order_update['slice_id'] = i
                            order_status = order_update['status']
                            filled_amount = order_update['filled']
                            remaining_amount = order_update['remaining']
                            order_update['multiplier'] = multiplier
                            position.executions[order_id] = order_update

                            if remaining_amount <= 0:
                                log(f"Limit order fully filled: {order_id}, order_update: {json.dumps(order_update, indent=4)}", log_level=LogLevel.INFO)
                                break

                        loop_freq_sec : int = max(1, param['loop_freq_ms']/1000)
                        await asyncio.sleep(loop_freq_sec)

                        elapsed_sec = time.time() - start_time
                        log(f"{position.ticker} waiting for order update ... elapsed_sec: {elapsed_sec}  / wait_threshold_sec: {wait_threshold_sec}")
                
                # Cancel hung limit order, resend as market
                if order_status!='closed':
                    # If no update from websocket, do one last fetch via REST
                    try:
                        order_update = await _fetch_order(order_id, position.ticker, exchange) 
                    except OrderNotFound as order_not_found_err:
                        log(f"fetch_order failed for order_id: {order_id}, {exchange.name} complaining: {order_not_found_err}. Sometimes exchanges explain OrderNotFound but trade actually executed. Please verify.")
                        
                        '''
                        Sometimes, due to Exchange implementation, they throw OrderNotFound exception even if order is executed.
                        
                        Example, Hyperliquid
                            https://github.com/ccxt/ccxt/issues/27113

                        You can confirm by manually checking Exchange UI that order was actually executed successfully!
                        
                        So below is best effort validation, given fetch_order failed, what else can you do? 
                        Obviously you can poll Exchange for current position, loop a number of times until it matches expectation, or not! 
                        '''
                        slice_executed, res = await _wait_for_slice_completion(
                            exchange=exchange,
                            ticker=position.ticker,
                            ticker_class=ticker_class,
                            multiplier=multiplier,
                            expected_amount_base_ccy=target_amount_base_ccy # This is always a positive number, even for shorts.
                            )
                        amount_base_ccy = res['amount_base_ccy'] if res else None
                        updated_position = res['updated_position'] if res else None
                        if not slice_executed:
                            '''
                            This is bad if order not executed successfully.
                            scenario 1. Orders for entry failed (Not too bad, if failed completely means you just missed an opportunity.)
                            scenario 2. Orders for unwind failed (Very bad, it means your directional exposure remains. Question is: How your strategy will be handling this?)
                            '''
                            # This is not respecting param['privacy_first'], it's a particularly important message.
                            err_msg = f"#ordernotfound Execution failed after OrderNotFound!!! target_amount_base_ccy: {target_amount_base_ccy} (Expected), amount_base_ccy: {amount_base_ccy} (Actual), reduce_only: {position.reduce_only}"
                            log(err_msg, log_level=LogLevel.ERROR)
                            raise ValueError(err_msg) from order_not_found_err
                        log(f"position update after order_not_found_err:")
                        log(f"{json.dumps(updated_position, indent=4)}")

                        order_update = {
                            'status' : 'closed',
                            
                            'average' : None, # This is an estimation!
                            'price' : None, # This is an estimation!

                            'filled' : None,
                            'amount' : None,

                            'remaining' : 0, # For perps, this is in number of contracts. In event fetch_order(order_id) failed, but trade actually executed!
                            'patch' : { # This is an estimation!
                                'average' : mid, 
                                'filled' : rounded_slice_amount_in_base_ccy,
                            }
                        }

                    order_update['slice_id'] = i
                    order_status = order_update['status']
                    filled_amount = order_update['filled']
                    remaining_amount = order_update['remaining']
                    order_update['multiplier'] = multiplier

                    position.executions[order_id] = order_update
                    executions[order_id] = order_update # This came in from REST, not ws. Thus you'd need to additionally append to "executions" which is a separate Dict.

                    if order_status!='closed' and remaining_amount:
                        log(f"Final order_update before cancel+resend: {json.dumps(order_update, indent=4)}", log_level=LogLevel.INFO)

                        try:
                            canellation_failed = False
                            cancelled_order = await exchange.cancel_order(order_id, position.ticker)
                            # warning: Some exchanges don't support remaining. CCXT generally set this to None (not zero) if this is the case.
                            # If exchange's cancel_order API don't support 'remaining', CCXT generally set 'remaining' to None
                            _remaining_amount = cancelled_order['remaining'] if 'remaining' in cancelled_order else None 
                            log(f"Successfully cancelled order {order_id}. remaining_amount: {_remaining_amount} as reported by exchange.")
                            # if _remaining_amount==None for sure need double check if full cancellation or partial fills.
                            # if _remaining_amount==0, generally it means the order was fully filled, in which case, we don't need recheck. 
                            if _remaining_amount is None:
                                # Not all exchanges will fill in 'remaining' field! If _remaining_amount is None, then double check. 
                                # We need be sure if cancelled order was completely cancelled? Or partial fills already happened? 
                                log(f"Re-confirming order cancellation for {order_id} ...")
                                cancelled_order_update = await _fetch_order(order_id, position.ticker, exchange) 
                                _remaining_amount = cancelled_order_update['remaining']
                                log(f"Final confirmation on order cancellation for {order_id}, remaining_amount: {_remaining_amount}")

                            if _remaining_amount:
                                remaining_amount = _remaining_amount

                        except Exception as cancel_error:
                            # This could be due to timing issue, the order you're trying to cancelled already filled.
                            canellation_failed = True
                            position.get_execution(order_id)['status'] = 'closed'

                        if not canellation_failed and remaining_amount:
                            position.get_execution(order_id)['status'] = 'canceled'

                            canceled_execution = executions[order_id] # You'd have an update thru ws upon cancel_order!
                            canceled_execution['slice_id'] = i
                            position.executions[order_id] = canceled_execution # Update position.executions!

                            log(f"Canceled unfilled/partial filled order: {order_id}. Resending remaining_amount: {remaining_amount} as market order.", log_level=LogLevel.INFO)
                            rounded_slice_amount_in_base_ccy = float(remaining_amount)
                            if remaining_amount>min_amount:
                                rounded_slice_amount_in_base_ccy = float(exchange.amount_to_precision(position.ticker, rounded_slice_amount_in_base_ccy))
                            if rounded_slice_amount_in_base_ccy>min_amount:
                                rounded_slice_amount_in_base_ccy = rounded_slice_amount_in_base_ccy
                            
                            if slice.time_in_force and slice.time_in_force in ['gft']:
                                continue

                            else:
                                if rounded_slice_amount_in_base_ccy>0:
                                    # Need fetch best prices again after waited all these seconds
                                    ob_res = await _fetch_order_book(position.ticker, exchange) 
                                    best_ask = ob_res['best_ask']
                                    best_bid = ob_res['best_bid']
                                    mid = ob_res['mid']

                                    default_max_slippage_bps = exchange.options['default_max_slippage_bps'] if 'default_max_slippage_bps' in exchange.options else 100
                                    if position.side=='buy':
                                        limit_price = best_ask * (1 + default_max_slippage_bps /10000)
                                    else:
                                        limit_price = best_bid * (1 - default_max_slippage_bps /10000)
                                    limit_price = float(exchange.price_to_precision(position.ticker, limit_price))
                                    executed_resent_order = await exchange.create_order(
                                        symbol=position.ticker,
                                        type='market',
                                        amount=remaining_amount,
                                        price = limit_price, # Even for market orders, still pass price. Some exchanges may require this. *5? We want a fat leg room as we just want to execute aggressively.
                                        side=position.side,
                                        params=order_params
                                    )
                                    
                                    executed_resent_order['slice_id'] = i
                                    average_price = executed_resent_order['average'] if ('average' in executed_resent_order and executed_resent_order['average'] and executed_resent_order['average']!=0) else rounded_limit_price
                                    
                                    order_id = executed_resent_order['id']
                                    order_status = executed_resent_order['status']
                                    executed_resent_order['multiplier'] = multiplier
                                    position.append_execution(order_id, executed_resent_order)
                                    order_update = executed_resent_order # Some orders get filled right away, in this case won't go thru the waiting loop below.

                                    log(f"Resent market order {order_id}. status: {order_status}, average_price: {average_price}, rounded_limit_price: {rounded_limit_price}. {json.dumps(executed_resent_order, indent=4)}")
                                    
                                    wait_threshold_sec = position.wait_fill_threshold_ms / 1000 

                                    start_time = time.time()
                                    elapsed_sec = time.time() - start_time
                                    while (
                                        (not order_status or order_status!='closed') 
                                        and (elapsed_sec < wait_threshold_sec) # What if update never comes?
                                    ):
                                        order_update = None
                                        if order_id in executions:
                                            order_update = executions[order_id]

                                        if order_update:
                                            order_update['slice_id'] = i
                                            order_id = order_update['id']
                                            order_status = order_update['status']
                                            filled_amount = order_update['filled']
                                            remaining_amount = order_update['remaining']
                                            position.executions[order_id] = order_update
                                            exchange.patch_create_order_response(average_price=average_price, create_order_response=order_update, order_type='market')

                                        elapsed_sec = time.time() - start_time
                                        log(f"Waiting for resent market order to close {order_id} ... elapsed_sec: {elapsed_sec} / wait_threshold_sec: {wait_threshold_sec}")

                                        loop_freq_sec : int = max(1, param['loop_freq_ms']/1000)
                                        await asyncio.sleep(loop_freq_sec)

                                    if (not order_status or order_status!='closed'):
                                        # If no update from websocket, do one last fetch via REST
                                        order_update = await _fetch_order(order_id, position.ticker, exchange) 
                                        order_update['slice_id'] = i
                                        order_status = order_update['status']
                                        filled_amount = order_update['filled']
                                        remaining_amount = order_update['remaining']
                                        order_update['multiplier'] = multiplier
                                        exchange.patch_create_order_response(average_price=average_price, create_order_response=order_update, order_type='market')
                                        position.executions[order_id] = order_update

                                        assert(order_status=='closed') # Market order not getting filled?
                                        executions[order_id] = order_update

                                    log(f"Resent market order {order_id} filled. status: {order_status}, filled_amount: {filled_amount}, remaining_amount: {remaining_amount} {json.dumps(order_update, indent=4)}")
                    else:
                        log(f"{position.ticker} {order_id} status (From REST): {json.dumps(order_update, indent=4)}")

                slice.dispatched_price = rounded_limit_price
                slice.dispatched_amount = rounded_slice_amount_in_base_ccy
                position.dispatched_slices.append(slice)

                log(f"Executed slice #{i}", log_level=LogLevel.INFO)
                log(f"{json.dumps(slice.to_dict(), indent=4)}")
                log(f"{position.ticker}, multiplier: {multiplier}, slice_amount_in_base_ccy: {slice_amount_in_base_ccy}, rounded_slice_amount_in_base_ccy, {rounded_slice_amount_in_base_ccy}", log_level=LogLevel.INFO)
                if position.order_type=='limit':
                    log(f"{position.ticker}, limit_price: {limit_price}, rounded_limit_price, {rounded_limit_price}", log_level=LogLevel.INFO)

            except Exception as slice_err:
                log(
                    f"Failed to execute #{i} slice: {slice.to_dict()}. {slice_err} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}",
                    log_level=LogLevel.ERROR
                    )
                raise slice_err
            finally:
                log(f"{position.ticker} done slice# {i}")
                i += 1
                
        log(f"{position.ticker} patch_executions")
        position.patch_executions()

        log(f"Dispatched slices:")
        for dispatched_slice in position.dispatched_slices:
            log(f"{json.dumps(dispatched_slice.to_dict(), indent=4)}")

        position.filled_amount = position.get_filled_amount()
        position.average_cost = position.get_average_cost()

        if param['fees_from_trades']:
            support_fetch_order_trades : bool = True

            for order_id in position.executions:
                try:    
                    order_trades = await exchange.fetch_order_trades(order_id, position.ticker)
                    
                except NotSupported:
                    support_fetch_order_trades = False

                    private_trades = await exchange.fetch_my_trades(position.ticker)
                    order_trades = [ trade for trade in private_trades if str(trade.get('order')) == str(order_id)]

                finally:
                    position.executions[order_id]['order_trades'] = order_trades
                    for trade in order_trades:
                        logger.info(f"{pformat(trade, indent=2, width=100)}")

        position.fees = position.get_fees()
        
        res = await _fetch_position(exchange, position.ticker, ticker_class, multiplier)
        amount_base_ccy = res['amount_base_ccy']
        updated_position = res['updated_position']
        if updated_position: # For spots, updated_position is null
            log(f"position update:")
            log(f"{json.dumps(updated_position, indent=4)}")
        position.pos = amount_base_ccy

        position.done_timestamp_ms = int(datetime.now().timestamp() * 1000)
        position.done = True

        log(f"Executions:")
        log(f"{json.dumps(position.to_dict(), indent=4)}")

        notification_summary = {
            'ticker' : position.ticker,
            'side' : position.side,
            'num_executions' : len(position.get_executions()),
            'filled_amount' : position.filled_amount if not param['privacy_first'] else "---",
            'average_cost' : position.average_cost,
            'pos' : position.pos if not param['privacy_first'] else "---",
            'done' : position.done
        }
        dispatch_notification(
            title=f"{param['current_filename']} {param['gateway_id']} execute_one_position done. {position.ticker} {position.side} {position.amount if not param['privacy_first'] else '---'}", 
            message=notification_summary, footer=param['notification']['footer'], 
            params=notification_params, 
            log_level=LogLevel.CRITICAL, 
            logger=logger
        )

    except Exception as position_execution_err:
        err_msg = f"{position.ticker}  Execution failed: {position_execution_err} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}"
        log(err_msg)

        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} {position.ticker} execute_one_position failed!!!", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.ERROR, logger=logger)

        position.done = False
        position.execution_err = err_msg
        
async def work(
    param : Dict,
    exchange : AnyExchange,
    redis_client : StrictRedis,
    notification_params : Dict[str, Any]
):
    gateway_hb_topic = param['mds']['topics']['gateway_hb_topic'].replace("$GATEWAY_ID$", param['gateway_id'])

    incoming_orders_topic_regex : str = param['incoming_orders_topic_regex']
    incoming_orders_topic_regex = incoming_orders_topic_regex.replace("$GATEWAY_ID$", param['gateway_id'])
    incoming_orders_topic_regex_pattern : Pattern = re.compile(incoming_orders_topic_regex)

    executions_publish_topic : str = param['executions_publish_topic'].replace("$GATEWAY_ID$", param['gateway_id'])

    # This is how we avoid reprocess same message twice. We check message hash and cache it.
    processed_hash_queue = deque(maxlen=10)
    
    executions : Dict[str, Dict[str, Any]] = {}
    asyncio.create_task(watch_orders_task(exchange, executions))

    asyncio.create_task(send_heartbeat(exchange))

    loop_i : int = 0
    while True:
        try:
            keys = redis_client.keys()
            for key in keys:
                try:
                    s_key : str = key.decode("utf-8")
                    if incoming_orders_topic_regex_pattern.match(s_key):
                        orders = None
                        message = redis_client.get(key)
                        if message:
                            message_hash = hashlib.sha256(message).hexdigest()
                            message = message.decode('utf-8')
                            if message_hash not in processed_hash_queue: # Dont process what's been processed before.
                                processed_hash_queue.append(message_hash)

                                orders = json.loads(message)
                                positions : List[DivisiblePosition] = [
                                    DivisiblePosition(
                                        ticker=order['ticker'],
                                        side=order['side'],
                                        amount=order['amount'],
                                        order_type=order['order_type'],
                                        leg_room_bps=order['leg_room_bps'],
                                        time_in_force=order['time_in_force'],
                                        reduce_only=order['reduce_only'],
                                        fees_ccy=order['fees_ccy'] if 'fees_ccy' in order else param['default_fees_ccy'],
                                        slices=order['slices'],
                                        wait_fill_threshold_ms=order['wait_fill_threshold_ms'] if order['wait_fill_threshold_ms']>0 else param['wait_fill_threshold_ms'],
                                        ref_price=order['ref_price'],
                                        max_slippage_from_ref_price_bps=order['max_slippage_from_ref_price_bps'],
                                        non_unified_params=order['non_unified_params'],
                                        uid=order['uid']
                                    )
                                    for order in orders
                                ]

                                dispatched_uids = [ position.uid for position in positions ]
                                log(f"dispatched_uids {dispatched_uids}")

                                start = time.time()
                                pending_executions = [ execute_one_position(exchange, position, param, executions, notification_params) for position in positions ]
                                await asyncio.gather(*pending_executions)
                                order_dispatch_elapsed_ms = int((time.time() - start) *1000)

                                i = 0
                                for position in positions:
                                    log(f"{i} {position.ticker}, {position.side} # executions: {len(position.get_executions())}, filled_amount: {position.filled_amount}, average_cost: {position.average_cost}, pos: {position.pos}, done: {position.done}, error: {position.execution_err}, order_dispatch_elapsed_ms: {order_dispatch_elapsed_ms}")
                                    i += 1

                                start = time.time()
                                if redis_client:
                                    redis_client.delete(key)

                                    '''
                                    https://redis.io/commands/set/
                                    '''
                                    expiry_sec : int = 60*15 # additional 15min
                                    _positions = [ position.to_dict() for position in positions ]
                                    redis_client.set(name=executions_publish_topic, value=json.dumps(_positions).encode('utf-8'), ex=60*15)
                                    redis_set_elapsed_ms = int((time.time() - start) *1000)

                                    log(f"positions published back to redis, redis_set_elapsed_ms: {redis_set_elapsed_ms}")

                except Exception as key_error:
                    log(
                        f"Failed to process {key}. Error: {key_error} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}",
                        log_level=LogLevel.ERROR
                        )
            
            if loop_i%10==0:
                gateway_hb = {
                    'gateway_id' : param['gateway_id'],
                    'timestamp_ms' : int(datetime.now().timestamp() * 1000)
                }
                redis_client.set(name=gateway_hb_topic, value=json.dumps(gateway_hb).encode('utf-8'), ex=int(param['mds']['redis']['gateway_hb_ttl_ms']/1000))

            if loop_i%1000==0:
                balances = await exchange.fetch_balance()
                log(f"{param['gateway_id']}: account balances {balances}")

        except Exception as loop_error:
            log(f"Error: {loop_error} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}")
        finally:
            loop_i += 1
            await asyncio.sleep(param['loop_freq_ms']/1000)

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
    
    fh = logging.FileHandler(f"ordergateway_{param['gateway_id']}.log", encoding='utf-8')
    fh.setLevel(log_level)
    fh.setFormatter(formatter)     
    logger.addHandler(fh)

    _param = param.copy()
    del _param['aws_kms_key_id']
    del _param['secret']
    del _param['passphrase']
    log(pformat(_param, indent=2, width=100)) # Pay attention: credentials not yet decrypted, but still safer to remove it.
    del _param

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

    notification_params : Dict[str, Any] = param['notification']

    if encrypt_decrypt_with_aws_kms:
        aws_kms_key_id = str(os.getenv('AWS_KMS_KEY_ID'))

        aws_kms = AwsKmsUtil(key_id=aws_kms_key_id, profile_name=None)
        api_key = aws_kms.decrypt(api_key.encode())
        secret = aws_kms.decrypt(secret.encode())
        if passphrase:
            passphrase = aws_kms.decrypt(passphrase.encode())
    
    redis_client : StrictRedis = init_redis_client()

    exchange : Union[AnyExchange, None] = await async_instantiate_exchange(
        gateway_id=param['gateway_id'],
        api_key=api_key,
        secret=secret,
        passphrase=passphrase,
        default_type=param['default_type'],
        default_sub_type=param['default_sub_type'],
        rate_limit_ms=param['rate_limit_ms'],
        default_max_slippage_bps=param['default_max_slippage_bps'],
        exchange_specific_options=param['exchange_specific_options'] if 'exchange_specific_options' in param else None,
        verbose=param['verbose'],
        pass_aiohttp_session=param['pass_aiohttp_session']
    )
    if exchange:
        # Once exchange instantiated, try fetch_balance to confirm connectivity and test credentials.
        balances = await exchange.fetch_balance()
        log(f"{param['gateway_id']}: account balances {balances}")
        dispatch_notification(title=f"{param['current_filename']} {param['gateway_id']} started", message=balances['total'] if not param['privacy_first'] else f"{param['gateway_id']} started", footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.CRITICAL, logger=logger)

        await work(param=param, exchange=exchange, redis_client=redis_client, notification_params=notification_params)

asyncio.run(main())
