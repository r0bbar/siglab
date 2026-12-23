import argparse
import asyncio
import enum
import hashlib
import json
import logging
import os
import re
import sys
import time
import traceback
import warnings
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytz
import requests
from dotenv import load_dotenv
from redis import StrictRedis

from siglab_py.util.aws_util import AwsKmsUtil
from siglab_py.util.notification_util import dispatch_notification

# pandas 2.x deprecation noise when concatenating frames that hold all-NA columns (manual_events rows).
warnings.filterwarnings('ignore', category=FutureWarning, message='The behavior of DataFrame concatenation')

current_filename = os.path.basename(__file__)
current_dir : str = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))

r'''
Sources (all free, no paid vendor):
    1. PRIMARY  - TradingView economic calendar (https://www.tradingview.com/economic-calendar/
                  endpoint): exact print time, actual, forecast/consensus, previous, importance.
                  No api key. Undocumented endpoint, so it is retried and treated defensively.
    2. GUARD    - FRED (St. Louis Fed, free api key): official US release DATES (no time of day,
                  no consensus). Used to assert nothing was missed; optionally plants a
                  placeholder row (source='fred_guard_no_time', 12:30 UTC) for a real gap.
    3. FALLBACK - an OpenAI compatible chat completion endpoint (--calendar_source llm, or
                  --llm_fallback Y): only used when the primary source returns nothing.

Polling regime:
    - once a day (full refresh, '--archive_hour_min'), and
    - every '--poll_interval_sec' (default 10s) from the scheduled print time of a
      pending event until its 'actual' is released, then back to idle until the next
      pending event (or the next daily refresh).

How to run (Windows).

Environment notes:
    PYTHONPATH must contain the folder that holds the 'siglab_py' package (the repo root,
    e.g. C:\dev\siglab), so the 'from siglab_py.util ...' imports resolve.
    Relative csv names resolve against the siglab_py package folder (the parent of
    market_data_providers), e.g. --export_csv_file_name economic_calanedar.csv
         -> C:\dev\siglab\siglab_py\economic_calanedar.csv
    The log file (economic_calendar_provider.log) is written to the CURRENT directory,
    so 'cd /d' into market_data_providers (as the batch file below does).
    manual_events.txt (optional, one event per line: dt,timezone,region,desc,posneg) is also
    read from the siglab_py package folder; when the file is absent it simply contributes nothing.
    'datetime' and --archive_hour_min/--poll_* are UTC.

1) One-off run from a console:
set PYTHONPATH=%PYTHONPATH%;C:\dev\siglab
cd /d C:\dev\siglab\siglab_py\market_data_providers
python economic_calendar_provider.py --calendar_source tradingview --regions united_states --lookback_days 7 --lookahead_days 2 --export_csv_file_name economic_calanedar.csv --archive_regions united_states,china --archive_lookback_days 90 --archive_lookahead_days 31 --archive_export_csv_file_name economic_calanedar_archive.csv --archive_hour_min 10:00 --poll_interval_sec 10 --full_economic_calendars_topic economic_calendars_full_ai --current_economic_calendars_topic economic_calendars_current_ai --redis_ttl_ms 900000 --num_intervals_current_ecoevents 24 --notification_info_url "https://discord.com/api/webhooks/xxx" --notification_critical_url "https://discord.com/api/webhooks/xxx" --notification_alert_url "https://discord.com/api/webhooks/xxx"

   #econprint notifications:
       dispatched the moment an 'actual' lands in the fast poll (apply_actuals -> notify_economic_prints),
       one message per print (deduped across the archive/current files), skipped on --dry_run Y or --enable_notifications N.
       CRITICAL when event_code is mapped (the blocking set), INFO otherwise. Loop errors go out at ERROR.
       Webhook urls are consumed by siglab_py.util.notification_util.dispatch_notification. --instance_name tags the title.
   event-pickup notifications:
       with --enable_notifications Y, every event normalize_tradingview_events picks up is dispatched
       (normalize_tradingview_events -> notify_tradingview_events). Title is the legacy OKX summary line
       "{instance_name} {region} {event_code} {pos_neg}", body is the normalized 'row' Dict. Deduped per event key,
       skipped on --dry_run Y or --enable_notifications N (the default).


   Redis publishing:
       --full_economic_calendars_topic economic_calendars_full_ai       -> the archive set (US + CN), refreshed every loop pass
       --current_economic_calendars_topic economic_calendars_current_ai -> events within +/- --num_intervals_current_ecoevents hours
       --redis_ttl_ms 900000 (15 min, must exceed the <= --idle_scan_interval_sec(60) idle tick)
   strategy_executor consumes it with --economic_calendar_source ai
   (its 'economic_calendars_full_$SOURCE$' then resolves to economic_calendars_full_ai).

2) Same thing as a batch file. Save the block below as economic_calendar_feed.bat
   next to this script (replace the placeholder keys before running it):

    @echo off
    setlocal
    set PYTHONPATH=%PYTHONPATH%;C:\dev\siglab
    cd /d C:\dev\siglab\siglab_py\market_data_providers

    rem Credentials - same manner as the legacy OKX economic calendar feed:
    rem   --encrypt_decrypt_with_aws_kms N : keys passed in clear text (testing only)
    rem   --encrypt_decrypt_with_aws_kms Y : pass the AWS KMS encrypted blobs plus --aws_kms_key_id,
    rem                                      AwsKmsUtil decrypts them at startup
    rem Fill in ONE block and leave the other commented out. No less-than / greater-than in a .bat
    rem (cmd treats those as redirection), hence plain-word placeholders.

    rem --- (a) clear text keys (testing only) ---
    set LLM_APIKEY=PASTE_YOUR_LLM_APIKEY_HERE
    set FRED_APIKEY=PASTE_YOUR_FRED_APIKEY_HERE
    set CRED_ARGS=--encrypt_decrypt_with_aws_kms N --llm_apikey "%LLM_APIKEY%" --fred_apikey "%FRED_APIKEY%"

    rem --- (b) AWS KMS encrypted keys (recommended) ---
    rem set KMS_KEY_ID=PASTE_YOUR_AWS_KMS_KEY_ID_HERE
    rem set LLM_APIKEY_ENC=PASTE_KMS_CIPHERTEXT_BLOB_FOR_LLM_APIKEY_HERE
    rem set FRED_APIKEY_ENC=PASTE_KMS_CIPHERTEXT_BLOB_FOR_FRED_APIKEY_HERE
    rem set CRED_ARGS=--encrypt_decrypt_with_aws_kms Y --aws_kms_key_id "%KMS_KEY_ID%" --llm_apikey "%LLM_APIKEY_ENC%" --fred_apikey "%FRED_APIKEY_ENC%"

    python economic_calendar_provider.py ^
        --calendar_source tradingview ^
        --regions united_states ^
        --lookback_days 7 ^
        --lookahead_days 2 ^
        --export_csv_file_name economic_calanedar.csv ^
        --archive_regions united_states,china ^
        --archive_lookback_days 90 ^
        --archive_lookahead_days 31 ^
        --archive_export_csv_file_name economic_calanedar_archive.csv ^
        --archive_hour_min 10:00 ^
        --poll_interval_sec 10 ^
        --poll_window_min 60 ^
        --llm_base_url https://token-plan.xxx.maas.aliyuncs.com/compatible-mode/v1 ^
        --llm_model_id deepseek-vx.x-flash-x.x ^
        --fred_guard Y ^
        --full_economic_calendars_topic economic_calendars_full_tradingview ^
        --current_economic_calendars_topic economic_calendars_current_tradingview ^
        --redis_ttl_ms 900000 ^
        --num_intervals_current_ecoevents 24 ^
        --notification_info_url https://discord.com/api/webhooks/xxx ^
        --notification_critical_url https://discord.com/api/webhooks/xxx ^
        --notification_alert_url https://discord.com/api/webhooks/xxx ^
        --enable_notifications Y ^
        %CRED_ARGS% %*

    rem keep the window open when startup fails (bad args / missing PYTHONPATH / missing module)
    if errorlevel 1 pause
    endlocal

    '%*' at the end forwards extra args, so a single refresh for testing is:
        economic_calendar_feed.bat --run_once Y
    and an offline smoke test without touching the live csv is:
        economic_calendar_feed.bat --dry_run Y --run_once Y --export_csv_file_name _tmp_calendar.csv --archive_export_csv_file_name _tmp_calendar_archive.csv

    Batch gotcha: the line continuation character is '^' and it must be the LAST character
    on the line - a trailing space after it breaks the command.

3) The same thing for the VS Code debugger: add this object to the "configurations" array in
   .vscode\launch.json. 'cwd' matters for the same reason as the batch file (log lands in the
   current directory, relative csv names resolve against the repo root):

    {
        "name" : "Python Debugger: economic calendar feed",
        "type" : "debugpy",
        "request" : "launch",
        "program" : "${workspaceFolder}\\market_data_providers\\economic_calendar_provider.py",
        "cwd" : "${workspaceFolder}\\market_data_providers",
        "console" : "integratedTerminal",
        "justMyCode" : false,
        "env" : {
            "PYTHONPATH" : "${workspaceFolder}"
        },
        "args" : [
            "--calendar_source", "tradingview",
            "--regions", "united_states",
            "--lookback_days", "7",
            "--lookahead_days", "2",
            "--export_csv_file_name", "economic_calanedar.csv",
            "--archive_regions", "united_states,china",
            "--archive_lookback_days", "90",
            "--archive_lookahead_days", "31",
            "--archive_export_csv_file_name", "economic_calanedar_archive.csv",
            "--archive_hour_min", "10:00",
            "--poll_interval_sec", "10",
            "--poll_window_min", "60",

            "--full_economic_calendars_topic", "economic_calendars_full_tradingview",
            "--current_economic_calendars_topic", "economic_calendars_current_tradingview",
            "--redis_ttl_ms", "900000",
            "--num_intervals_current_ecoevents", "24",

            "--notification_info_url", "https://discord.com/api/webhooks/xxx",
            "--notification_critical_url", "https://discord.com/api/webhooks/xxx",
            "--notification_alert_url", "https://discord.com/api/webhooks/xxx",

            "--llm_base_url", "https://token-plan.xxx.maas.aliyuncs.com/compatible-mode/v1",
            "--llm_model_id", "deepseek-vx.x-flash-xxxx",

            "--encrypt_decrypt_with_aws_kms", "Y",
            "--aws_kms_key_id", "<aws kms key id>",
            "--llm_apikey", "<kms encrypted llm apikey blob>",
            "--fred_apikey", "<kms encrypted fred apikey blob>",

            "--fred_guard", "Y",
            "--verbose", "Y"
        ]
    }

   Credentials in launch.json - same manner as the legacy OKX economic calendar feed:
       --encrypt_decrypt_with_aws_kms Y + --aws_kms_key_id + encrypted blobs  -> AwsKmsUtil
           decrypts --llm_apikey and --fred_apikey at startup (shape above).
       --encrypt_decrypt_with_aws_kms N + plain keys                          -> testing only.
       VS Code also substitutes env vars inside "args", which keeps secrets out of the file:
           "--llm_apikey", "${env:LLM_APIKEY_ENC}",
           "--fred_apikey", "${env:FRED_APIKEY_ENC}",
           "--aws_kms_key_id", "${env:AWS_KMS_KEY_ID}",
       (use ${env:LLM_APIKEY} / ${env:FRED_APIKEY} for the clear text variant).

   That one runs as a daemon (no --run_once), so breakpoints in the poll loop are reachable.
   Two companion configurations are worth keeping next to it - an offline smoke test and an
   LLM-mode run (secrets stay in .env, not in launch.json):

    {
        "name" : "Python Debugger: econ calendar (offline dry run)",
        "type" : "debugpy",
        "request" : "launch",
        "program" : "${workspaceFolder}\\market_data_providers\\economic_calendar_provider.py",
        "cwd" : "${workspaceFolder}\\market_data_providers",
        "console" : "integratedTerminal",
        "justMyCode" : false,
        "env" : {
            "PYTHONPATH" : "${workspaceFolder}"
        },
        "args" : [
            "--dry_run", "Y",
            "--run_once", "Y",
            "--export_csv_file_name", "_tmp_calendar.csv",
            "--archive_export_csv_file_name", "_tmp_calendar_archive.csv"
        ]
    }

    {
        "name" : "Python Debugger: econ calendar (LLM mode)",
        "type" : "debugpy",
        "request" : "launch",
        "program" : "${workspaceFolder}\\market_data_providers\\economic_calendar_provider.py",
        "cwd" : "${workspaceFolder}\\market_data_providers",
        "console" : "integratedTerminal",
        "justMyCode" : false,
        "env" : {
            "PYTHONPATH" : "${workspaceFolder}"
        },
        "args" : [
            "--calendar_source", "llm",
            "--llm_base_url", "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
            "--llm_model_id", "deepseek-vx.x-flash-xxxx",
            "--encrypt_decrypt_with_aws_kms", "Y",
            "--aws_kms_key_id", "<aws kms key id>",
            "--llm_apikey", "<kms encrypted llm apikey blob>",
            "--fred_apikey", "<kms encrypted fred apikey blob>",
            "--llm_fallback", "Y",
            "--notification_info_url", "https://discord.com/api/webhooks/xxx",
            "--notification_critical_url", "https://discord.com/api/webhooks/xxx",
            "--notification_alert_url", "https://discord.com/api/webhooks/xxx",
            "--run_once", "Y"
        ]
    }

   Notes:
       "type": "debugpy" is the current MS Python extension; older installs want "python".
       Key precedence at runtime: command-line arg, then the launch.json "env" block, then .env.
       Keep real values in .env or ${env:...} so launch.json itself stays safe to commit.
       justMyCode = false lets you step into siglab_py / exchanges while debugging.
       Add "--poll_interval_sec", "1" to the first config if you want to watch the fast poll
       fire repeatedly while stepping through it.
       For the notification webhooks use env substitution, so no webhook url lands in launch.json:
           "--notification_info_url", "${env:NOTIFICATION_INFO_URL}",
           "--notification_critical_url", "${env:NOTIFICATION_CRITICAL_URL}",
           "--notification_alert_url", "${env:NOTIFICATION_ALERT_URL}",
       The offline dry run config needs none of them: --dry_run Y skips notifications on purpose.

4) Keep it running across logins (Task Scheduler), so the daily refresh and the 10s print
   polls happen unattended:
    schtasks /create /tn "economic_calendar_feed" /sc onlogon /ru %USERNAME% /tr "C:\dev\siglab\siglab_py\market_data_providers\economic_calendar_feed.bat"
   The script is a daemon by design: it does NOT exit after the daily refresh, it idles at
   --idle_scan_interval_sec (60) and shortens the sleep so it wakes exactly at the next
   scheduled print. Use --run_once Y only for testing (one refresh, then exit).

5) LLM mode / LLM fallback (OpenAI compatible) - optional, this is the only part that costs
   tokens. Add to the same command line:
    --calendar_source llm --llm_base_url https://token-plan.xxx.maas.aliyuncs.com/compatible-mode/v1 --llm_apikey xxx --llm_model_id deepseek-vx.x-flash-xxxx --llm_fallback Y
   Credentials can also come from .env: LLM_APIKEY / LLM_BASE_URL / LLM_MODEL_ID, and
   --encrypt_decrypt_with_aws_kms Y --aws_kms_key_id xxx to decrypt them with AWS KMS
   (pass the encrypted blob as --llm_apikey / --fred_apikey).

6) Smoke test - no network, no keys, writes a fixture calendar into this folder:
python .\market_data_providers\economic_calendar_provider.py --dry_run Y --run_once Y --export_csv_file_name C:\dev\siglab\siglab_py\market_data_providers\_tmp_economic_calanedar.csv --archive_export_csv_file_name C:\dev\siglab\siglab_py\market_data_providers\_tmp_economic_calanedar_archive.csv
'''

class LogLevel(Enum):
    CRITICAL = 50
    ERROR = 40
    WARNING = 30
    INFO = 20
    DEBUG = 10
    NOTSET = 0

logging.Formatter.converter = time.gmtime
logger: logging.Logger = logging.getLogger()
log_level: int = logging.INFO
logger.setLevel(log_level)
format_str: str = '%(asctime)s %(message)s'
formatter: logging.Formatter = logging.Formatter(format_str)
sh: logging.StreamHandler = logging.StreamHandler()
sh.setLevel(log_level)
sh.setFormatter(formatter)
logger.addHandler(sh)
fh = logging.FileHandler(f"economic_calendar_provider.log")
fh.setLevel(log_level)
fh.setFormatter(formatter)
logger.addHandler(fh)

'''
Columns we keep. Same names/order as the OKX feed so existing readers
(backtest_core.py, macd_crosses_targets_from_level_15m_tc.py, strategy_executor.py) keep working.
Dropped (no longer needed): 1m_volume, 1m_close-open, 1m_open, 1m_high, 1m_close, 1m_chg_bps,
15m_*, 30m_*, 1h_*, 12h_*, 1d_*, dayofweek, posneg
'''
CALENDAR_COLUMNS : List[str] = [
    'region', 'calendarId', 'category', 'event', 'event_code', 'datetime',
    'actual', 'forecast', 'previous', 'pos_neg',
    'calendar_item_timestamp_ms', 'calendar_item_timestamp_sec',
    'refDate', 'importance', 'ccy', 'unit', 'source',
    'year', 'month', 'day', 'hour', 'minute'
]

# Columns a fresh LLM answer may legitimately complete/overwrite on an existing row.
MERGE_FILL_COLUMNS : List[str] = ['category', 'importance', 'ccy', 'unit', 'refDate', 'actual', 'forecast', 'previous']

EconomicCalendarEventPosNeg : enum = enum.Enum('PosNeg', 'UNDEFINED SMALLER_BETTER BIGGER_BETTER')

# LLM region output -> the 'region' column convention the OKX feed used.
REGION_MAP : Dict[str, str] = {
    'united states' : 'united_states',
    'united_states' : 'united_states',
    'us' : 'united_states',
    'u.s.' : 'united_states',
    'usa' : 'united_states',
    'america' : 'united_states',
    'china' : 'china',
    'cn' : 'china',
    'prc' : 'china',
}

# Canonical event names - copied from the legacy OKX feed so event_code stays identical.
EVENT_NAME_MAP : Dict[str, str] = {
    'Core Inflation Rate MoM' : 'core_inflation_rate_mom',
    'Core Inflation Rate YoY' : 'core_inflation_rate_yoy',
    'Inflation Rate MoM' : 'inflation_rate_mom',
    'Inflation Rate YoY' : 'inflation_rate_yoy',
    'Fed Interest Rate Decision' : 'fed_interest_rate_decision',
    'Core PCE Price Index MoM' : 'core_pce_price_index_mom',
    'Core PCE Price Index YoY' : 'core_pce_price_index_yoy',
    'Unemployment Rate' : 'unemployment_rate',
    'Non Farm Payrolls' : 'non_farm_payrolls',
    'JOLTs Job Openings' : 'jolts_job_openings',

    'ISM Manufacturing PMI' : 'ism_manufacturing_pmi',
    'ISM Services PMI' : 'ism_services_pmi',

    'Building Permits Prel' : 'building_permits_prel',
    'Dallas Fed Manufacturing Index' : 'dallas_fed_manufacturing_index',
    '3-Month Bill Auction' : '3m_bill_auction',
    '6-Month Bill Auction' : '6m_bill_auction',

    'GDP Growth Rate QoQ Final' : 'gdp_growth_rate_qoq_final',
    'GDP Growth Rate QoQ Adv' : 'gdp_growth_rate_qoq_adv',
    'GDP Growth Rate YoY' : 'gdp_growth_rate_yoy',

    # Careful with spelling here
    'GDP Growth Rate QoQ 1st Est' : 'gdp_growth_rate_qoq_est',
    'GDP Growth Rate QoQ 2nd Est' : 'gdp_growth_rate_qoq_est',
    'GDP Growth Rate QoQ 3rd Est' : 'gdp_growth_rate_qoq_est',
    'GDP Growth Rate QoQ 4th Est' : 'gdp_growth_rate_qoq_est'
}

EVENT_NAME_REGEX_MAP : Dict[str, str] = {
    r"Fed(?:s)? Chair ([\w\s]+?) Speech" : 'fed_chair_speech'
}

# Which direction of surprise is 'good' for risk. Same table as the OKX feed.
EVENT_POSNEG_MAP : Dict[str, Any] = {
    'core_inflation_rate_mom' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'core_inflation_rate_yoy' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'inflation_rate_mom' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'inflation_rate_yoy' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'fed_interest_rate_decision' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'core_pce_price_index_mom' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'core_pce_price_index_yoy' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'unemployment_rate' : EconomicCalendarEventPosNeg.BIGGER_BETTER, # more people out of job better as FEDs in position to ease.
    'non_farm_payrolls' : EconomicCalendarEventPosNeg.SMALLER_BETTER, # more people out of job better as FEDs in position to ease.
    'jolts_job_openings' : EconomicCalendarEventPosNeg.BIGGER_BETTER,

    'ism_manufacturing_pmi' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'ism_services_pmi' : EconomicCalendarEventPosNeg.BIGGER_BETTER,

    'gdp_growth_rate_qoq_final' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'gdp_growth_rate_qoq' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'gdp_growth_rate_yoy' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'gdp_growth_rate_qoq_adv' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'gdp_growth_rate_qoq_est' : EconomicCalendarEventPosNeg.BIGGER_BETTER
}

'''
TradingView economic calendar (https://www.tradingview.com/economic-calendar/) - the free,
keyless source that backs the public widget. Its title strings are (nearly) identical to the
OKX event names, but a handful differ, so title -> event_code needs its own table.
Codes added here did not exist in the OKX era (they arrived as event_code=''), so they only
take effect for pos_neg / blocking once they are also listed in the backtest's
mapped_event_codes param.
'''
TV_EVENT_NAME_MAP : Dict[str, str] = {
    'PPI MoM' : 'producer_price_index_mom',
    'Retail Sales MoM' : 'retail_sales_mom',
    'Retail Sales YoY' : 'retail_sales_yoy',
    'Personal Spending MoM' : 'personal_spending_mom',
    'Personal Income MoM' : 'personal_income_mom',
    'Durable Goods Orders MoM' : 'durable_goods_orders_mom',
    'Housing Starts' : 'housing_starts',
    'Existing Home Sales' : 'existing_home_sales',
    'Michigan Consumer Sentiment Prel' : 'michigan_consumer_sentiment_prel',
    'Balance of Trade' : 'balance_of_trade',
    'Exports YoY' : 'exports_yoy',
    'Industrial Production YoY' : 'industrial_production_yoy',
    'NBS Manufacturing PMI' : 'nbs_manufacturing_pmi',
    'RatingDog Manufacturing PMI' : 'ratingdog_manufacturing_pmi',
    'Caixin Manufacturing PMI' : 'ratingdog_manufacturing_pmi',
    '3-Month Bill Auction' : '3m_bill_auction',
    '6-Month Bill Auction' : '6m_bill_auction'
}

# TradingView labels the FOMC decision just 'Interest Rate', so it is region qualified below.
TV_REGION_SPECIFIC_EVENT_CODES : Dict[str, Dict[str, str]] = {
    'united_states' : {
        'interest rate' : 'fed_interest_rate_decision',
        'fed interest rate decision' : 'fed_interest_rate_decision',
        'fed press conference' : ''
    }
}

# pos_neg direction for the new codes (same SMALLER_BETTER / BIGGER_BETTER semantics).
EVENT_POSNEG_MAP.update({
    'producer_price_index_mom' : EconomicCalendarEventPosNeg.SMALLER_BETTER,
    'building_permits_prel' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'retail_sales_mom' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'retail_sales_yoy' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'personal_spending_mom' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'personal_income_mom' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'durable_goods_orders_mom' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'housing_starts' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'existing_home_sales' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'michigan_consumer_sentiment_prel' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'balance_of_trade' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'exports_yoy' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'industrial_production_yoy' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'nbs_manufacturing_pmi' : EconomicCalendarEventPosNeg.BIGGER_BETTER,
    'ratingdog_manufacturing_pmi' : EconomicCalendarEventPosNeg.BIGGER_BETTER
})

TV_BASE_URL : str = 'https://economic-calendar.tradingview.com/events'
TV_COUNTRY_BY_REGION : Dict[str, str] = {'united_states' : 'US', 'china' : 'CN'}
TV_CATEGORY_MAP : Dict[str, str] = {
    'infl' : 'Inflation Rate',
    'prce' : 'Inflation Rate',
    'ints' : 'Interest Rate',
    'mny' : 'Interest Rate',
    'labr' : 'Employment',
    'gdp' : 'GDP Growth Rate',
    'bsnss' : 'Business Confidence',
    'cnsm' : 'Consumer Confidence',
    'hse' : 'Housing',
    'trde' : 'Balance of Trade',
    'trd' : 'Balance of Trade',
    'gvbd' : 'Bonds',
    'hlth' : 'Health'
}
TV_IMPORTANCE_TO_IMPORTANCE : Dict[int, int] = {1 : 3, 0 : 2, -1 : 1} # TradingView -1/0/1 -> OKX 1..3 scale

'''
FRED (St. Louis Fed) guard rails. Free, official, but release dates come back as a DATE only
(no time of day) and there is no consensus - so FRED is used to assert "did we miss a release
date", never to schedule the intraday poll.
'''
FRED_BASE_URL : str = 'https://api.stlouisfed.org/fred'
FRED_RELEASE_NAME_PATTERNS : Dict[str, str] = {
    'consumer price index' : 'core_inflation_rate_yoy',   # release 10, carries CPI MoM/YoY + core
    'employment situation' : 'non_farm_payrolls',         # release 50, NFP + unemployment rate
    'producer price index' : 'producer_price_index_mom',   # release 46
    'personal income and outlays' : 'core_pce_price_index_mom', # release 54, PCE
    'gross domestic product' : 'gdp_growth_rate_qoq_final',     # release 53
    'advance monthly retail trade' : 'retail_sales_mom',   # release 9
    'job openings and labor turnover' : 'jolts_job_openings', # release 192
    'new residential construction' : 'building_permits_prel'  # housing starts / permits
}

param : Dict = {
    'manul_event_file_name' : 'manual_events.txt',
    'current_filename' : current_filename,
    'enable_notifications' : False, # master switch for #econprint + event-pickup notifications - see --enable_notifications

    'notification' : {
        'footer' : None,

        # slack webhook url's for notifications
        'slack' : {
            'info' : { 'webhook_url' : None },
            'critical' : { 'webhook_url' : None },
            'alert' : { 'webhook_url' : None },
        }
    },

    # OpenAI compatible endpoint
    'llm' : {
        'base_url' : 'https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1',
        'apikey' : None,
        'model_id' : 'deepseek-v4.1-flash-1017',
        'timeout_sec' : 120,
        'max_tokens' : 8192,
        'temperature' : 0.0,
        'json_mode' : True,
        'max_days_per_call' : 31,   # long archive windows are chunked into <= N day calls
        'max_calls_per_day' : 2000, # hard safety rail on daily token spend
        'max_retries' : 3,
        'cost_per_1m_input_tokens' : 0.0, # set to your contract price to see $ in the log
        'cost_per_1m_output_tokens' : 0.0,
    },

    'timezone' : 'UTC', # The OKX archive's 'datetime' is UTC-naive (Fed 2024-05-01 18:00 == 14:00 ET), so stay UTC for continuity.
    'source' : 'tradingview',
    'calendar_source' : 'tradingview', # 'tradingview' (free, no key) | 'llm' (OpenAI compatible)

    # TradingView economic calendar (free, keyless)
    'tv' : {
        'base_url' : TV_BASE_URL,
        'timeout_sec' : 60,
        'max_days_per_call' : 31,
        'min_importance' : 1,       # 1 = high only, same universe as the OKX feed's importance=high
        'poll_lookback_min' : 120,  # fast poll window around 'now'
        'poll_lookahead_min' : 30,
        'max_retries' : 3
    },

    # FRED guard rails (free, official, date-only)
    'fred' : {
        'base_url' : FRED_BASE_URL,
        'apikey' : None,
        'guard' : True,             # assert FRED's US release dates all landed in the csv
        'stub_missing' : False,     # insert a placeholder row when FRED says a release happened and TV missed it
        'timeout_sec' : 60,
        'max_retries' : 2
    },

    'poll_interval_sec' : 10,      # fast poll cadence once a scheduled print is due
    'poll_window_min' : 60,        # keep polling for 'actual' up to N minutes past the event
    'poll_max_attempts' : 180,     # hard cap of fast polls per due-event batch
    'idle_scan_interval_sec' : 60, # idle tick when nothing is due

    # redis publishing - same keys/topics shape as the legacy OKX feed
    'mds' : {
        'topics' : {
            'full_economic_calendars_topic' : None,
            'current_economic_calendars_topic' : None,
        },
        'redis' : {
            'host' : 'localhost',
            'port' : 6379,
            'db' : 0,
            'ttl_ms' : 1000 * 60 * 15
        }
    },
    'num_intervals_current_ecoevents' : 24, # 'current' window, +/- N hours around now

    'usage' : { # runtime counters, not parse args
        'calls' : 0,
        'input_tokens' : 0,
        'output_tokens' : 0,
        'day' : None,
    },
}

def parse_args():
    parser = argparse.ArgumentParser() # type: ignore

    parser.add_argument("--instance_name", help="Instance name", default=None)

    # --- LLM endpoint (OpenAI compatible) ---
    parser.add_argument("--llm_base_url", help="OpenAI compatible base url, e.g. https://host/compatible-mode/v1. /chat/completions is appended.", default=param['llm']['base_url'])
    parser.add_argument("--llm_apikey", help="LLM apikey. Decrypted with AWS KMS when --encrypt_decrypt_with_aws_kms Y.", default=None)
    parser.add_argument("--llm_model_id", help="Model id, e.g. deepseek-v4.1-flash-1017", default=param['llm']['model_id'])
    parser.add_argument("--llm_timeout_sec", help="HTTP timeout per LLM call. Default: 120", default=param['llm']['timeout_sec'])
    parser.add_argument("--llm_max_tokens", help="max_tokens per LLM call. Default: 8192", default=param['llm']['max_tokens'])
    parser.add_argument("--llm_temperature", help="Sampling temperature. Default: 0.0", default=param['llm']['temperature'])
    parser.add_argument("--llm_json_mode", help="Y (default): send response_format=json_object, auto falls back if the endpoint rejects it.", default='Y')
    parser.add_argument("--llm_max_days_per_call", help="Slice long windows into <= N day calls. Default: 31", default=param['llm']['max_days_per_call'])
    parser.add_argument("--llm_max_calls_per_day", help="Hard cap on LLM calls per local day. Default: 2000", default=param['llm']['max_calls_per_day'])
    parser.add_argument("--llm_max_retries", help="Retries on 429/5xx/network errors. Default: 3", default=param['llm']['max_retries'])
    parser.add_argument("--llm_cost_per_1m_input_tokens", help="Optional, for cost logging. Default: 0 (logs tokens only)", default=param['llm']['cost_per_1m_input_tokens'])
    parser.add_argument("--llm_cost_per_1m_output_tokens", help="Optional, for cost logging. Default: 0 (logs tokens only)", default=param['llm']['cost_per_1m_output_tokens'])

    # --- credential handling (same manner as the legacy OKX economic calendar feed) ---
    parser.add_argument("--encrypt_decrypt_with_aws_kms", help="Y or N. If N, --llm_apikey is used as given (Not recommended, for testing only). If Y, it is decrypted using AWS KMS key.", default='N')
    parser.add_argument("--aws_kms_key_id", help="AWS KMS key ID (falls back to AWS_KMS_KEY_ID env var)", default=None)

    parser.add_argument("--verbose", help="logging verbosity, Y or N (default).", default='N')

    # --- calendar windows / output ---
    parser.add_argument("--regions", help="comma separated, default: united_states", default="united_states")
    parser.add_argument("--lookback_days", help="default: 7 days", default=7)
    parser.add_argument("--lookahead_days", help="default: 2 days", default=2)
    parser.add_argument("--export_csv_file_name", help="default: economic_calanedar.csv. 'Current' calendars are written here.", default="economic_calanedar.csv")

    parser.add_argument("--archive_regions", help="comma separated, default: united_states,china", default="united_states,china")
    parser.add_argument("--archive_lookback_days", help="default: 90 days", default=90)
    parser.add_argument("--archive_lookahead_days", help="default: 31 days", default=31)
    parser.add_argument("--archive_export_csv_file_name", help="default: economic_calanedar_archive.csv", default="economic_calanedar_archive.csv")
    parser.add_argument("--archive_hour_min", help="Local hour:minute of the daily full refresh, default: 01:00", default="01:00")

    # --- polling ---
    parser.add_argument("--poll_interval_sec", help="Fast poll cadence after a scheduled print. Default: 10", default=param['poll_interval_sec'])
    parser.add_argument("--poll_window_min", help="Keep polling an event up to N minutes past its scheduled time. Default: 60", default=param['poll_window_min'])
    parser.add_argument("--poll_max_attempts", help="Hard cap of fast polls per due-event batch. Default: 180", default=param['poll_max_attempts'])
    parser.add_argument("--idle_scan_interval_sec", help="Idle tick when no event is due. Default: 60", default=param['idle_scan_interval_sec'])

    parser.add_argument("--timezone", help="Timezone of the 'datetime' column. Default: Asia/Hong_Kong", default=param['timezone'])
    parser.add_argument("--source", help="Value written to the 'source' column. Default: tradingview", default=param['source'])

    parser.add_argument("--run_once", help="Y: one daily refresh (plus one due-event poll pass) then exit. Default: N", default='N')
    parser.add_argument("--dry_run", help="Y: no network, use a local fixture calendar (smoke test). Default: N", default='N')

    # --- source selection (TradingView primary, FRED guard rails, LLM optional) ---
    parser.add_argument("--calendar_source", help="'tradingview' (free, keyless, default) or 'llm' (OpenAI compatible).", default=param['calendar_source'])
    parser.add_argument("--tv_min_importance", help="TradingView importance filter: 1=high only (default), 0=medium+, -1=all", default=param['tv']['min_importance'])
    parser.add_argument("--tv_poll_lookback_min", help="Fast poll window, minutes before now. Default: 120", default=param['tv']['poll_lookback_min'])
    parser.add_argument("--tv_poll_lookahead_min", help="Fast poll window, minutes after now. Default: 30", default=param['tv']['poll_lookahead_min'])
    parser.add_argument("--fred_apikey", help="FRED api key (free). Enables the release-date guard rail. Decrypted with AWS KMS when --encrypt_decrypt_with_aws_kms Y.", default=None)
    parser.add_argument("--fred_guard", help="Y (default): assert every FRED US release date landed in the csv. N: off.", default='Y')
    parser.add_argument("--fred_stub_missing", help="Y: insert a placeholder row for a FRED release the primary source missed. Default: N", default='N')
    parser.add_argument("--llm_fallback", help="Y: ask the LLM for a window when the primary source returns nothing. Default: N", default='N')

    # --- redis publishing (same args/keys as the legacy OKX feed) ---
    parser.add_argument("--full_economic_calendars_topic", help="redis topic calendars (Fullset) published to. Default: None", default=None)
    parser.add_argument("--current_economic_calendars_topic", help="redis topic 'current' calendars published to. Default: None", default=None)
    parser.add_argument("--redis_ttl_ms", help="TTL for items published to redis. Default: 1000*60*15 (i.e. 15min)", default=1000*60*15)
    parser.add_argument("--num_intervals_current_ecoevents", help="For an economic event to be considered 'current', the event need to happen within +/- 'num_intervals_current_ecoevents' hours. Default: 24 hours", default=24)

    # --- notifications (same args/keys as the legacy OKX feed) ---
    parser.add_argument("--notification_info_url", help="Notification webhook url (Discord or Slack) for INFO", default=None)
    parser.add_argument("--notification_critical_url", help="Notification webhook url (Discord or Slack) for CRITICAL", default=None)
    parser.add_argument("--notification_alert_url", help="Notification webhook url (Discord or Slack) for ERROR", default=None)
    parser.add_argument("--enable_notifications", help="Y: dispatch notifications (#econprint when an actual lands, event pickup for each calendar row). Default: N", default='N')

    args = parser.parse_args()

    param['instance_name'] = args.instance_name.strip().lower() if args.instance_name else ""
    param['enable_notifications'] = (str(args.enable_notifications).upper() == 'Y')

    param['llm']['base_url'] = args.llm_base_url
    param['llm']['apikey'] = args.llm_apikey
    param['llm']['model_id'] = args.llm_model_id
    param['llm']['timeout_sec'] = int(args.llm_timeout_sec)
    param['llm']['max_tokens'] = int(args.llm_max_tokens)
    param['llm']['temperature'] = float(args.llm_temperature)
    param['llm']['json_mode'] = (str(args.llm_json_mode).upper() == 'Y')
    param['llm']['max_days_per_call'] = int(args.llm_max_days_per_call)
    param['llm']['max_calls_per_day'] = int(args.llm_max_calls_per_day)
    param['llm']['max_retries'] = int(args.llm_max_retries)
    param['llm']['cost_per_1m_input_tokens'] = float(args.llm_cost_per_1m_input_tokens)
    param['llm']['cost_per_1m_output_tokens'] = float(args.llm_cost_per_1m_output_tokens)

    param['encrypt_decrypt_with_aws_kms'] = (str(args.encrypt_decrypt_with_aws_kms).upper() == 'Y')
    param['aws_kms_key_id'] = args.aws_kms_key_id
    param['verbose'] = (str(args.verbose).upper() == 'Y')

    param['regions'] = args.regions.split(',')
    param['lookback_days'] = int(args.lookback_days)
    param['lookahead_days'] = int(args.lookahead_days)
    param['export_csv_file_name'] = args.export_csv_file_name

    param['archive_regions'] = args.archive_regions.split(',')
    param['archive_lookback_days'] = int(args.archive_lookback_days)
    param['archive_lookahead_days'] = int(args.archive_lookahead_days)
    param['archive_export_csv_file_name'] = args.archive_export_csv_file_name
    param['archive_hour_min'] = args.archive_hour_min
    param['archive_hour'] = int(param['archive_hour_min'].split(":")[0])
    param['archive_min'] = int(param['archive_hour_min'].split(":")[-1])

    param['poll_interval_sec'] = int(args.poll_interval_sec)
    param['poll_window_min'] = int(args.poll_window_min)
    param['poll_max_attempts'] = int(args.poll_max_attempts)
    param['idle_scan_interval_sec'] = int(args.idle_scan_interval_sec)

    param['timezone'] = args.timezone
    param['source'] = args.source

    param['run_once'] = (str(args.run_once).upper() == 'Y')
    param['dry_run'] = (str(args.dry_run).upper() == 'Y')

    param['calendar_source'] = str(args.calendar_source).strip().lower()
    param['tv']['min_importance'] = int(args.tv_min_importance)
    param['tv']['poll_lookback_min'] = int(args.tv_poll_lookback_min)
    param['tv']['poll_lookahead_min'] = int(args.tv_poll_lookahead_min)
    param['fred']['apikey'] = args.fred_apikey
    param['fred']['guard'] = (str(args.fred_guard).upper() == 'Y')
    param['fred']['stub_missing'] = (str(args.fred_stub_missing).upper() == 'Y')
    param['llm_fallback'] = (str(args.llm_fallback).upper() == 'Y')

    param['mds']['topics']['full_economic_calendars_topic'] = args.full_economic_calendars_topic
    param['mds']['topics']['current_economic_calendars_topic'] = args.current_economic_calendars_topic
    param['mds']['redis']['ttl_ms'] = int(args.redis_ttl_ms)
    param['num_intervals_current_ecoevents'] = int(args.num_intervals_current_ecoevents)

    param['notification']['slack']['info']['webhook_url'] = args.notification_info_url
    param['notification']['slack']['critical']['webhook_url'] = args.notification_critical_url
    param['notification']['slack']['alert']['webhook_url'] = args.notification_alert_url
    param['notification']['footer'] = f"From {param['current_filename']}"

    if param['verbose']:
        logger.setLevel(logging.DEBUG)
        sh.setLevel(logging.DEBUG)
        fh.setLevel(logging.DEBUG)

    _param = {k: v for k, v in param.items() if k != 'usage'}
    _param['llm'] = dict(param['llm'])
    if _param['llm'].get('apikey'):
        _param['llm']['apikey'] = '***'
    _param['fred'] = dict(param['fred'])
    if _param['fred'].get('apikey'):
        _param['fred']['apikey'] = '***'
    _param['notification'] = dict(param['notification'])
    _param['notification']['slack'] = {
        level_name : { 'webhook_url' : ('***' if level_config.get('webhook_url') else None) }
        for level_name, level_config in param['notification']['slack'].items()
    }
    logger.info(f"param: {json.dumps(_param, indent=2, default=str)}")

def local_timezone():
    return pytz.timezone(param['timezone'])

def local_now() -> datetime:
    '''Naive local wall clock time, same convention as the OKX feed's 'datetime' column.'''
    return datetime.now(local_timezone()).replace(tzinfo=None)

def to_local_timestamp_sec(dt_local : datetime) -> int:
    return int(local_timezone().localize(dt_local).timestamp())

def _to_naive_local(dt : datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(local_timezone()).replace(tzinfo=None)
    return dt

def parse_event_datetime(value : Any) -> Optional[datetime]:
    '''Accepts datetime, ISO8601 (with optional offset) or a handful of plain formats. Returns naive local time.'''
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return _to_naive_local(value)
    s = str(value).strip()
    if not s:
        return None
    iso_dt : Optional[datetime] = None
    try:
        iso_dt = datetime.fromisoformat(s.replace('Z', '+00:00'))
    except ValueError:
        iso_dt = None
    if iso_dt is not None:
        return _to_naive_local(iso_dt)
    for fmt in ['%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d', '%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M']:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None

def parse_metric_number(value : Any) -> Optional[float]:
    '''
    '0.3%' -> 0.3, '303K' -> 303000, '8.756M' -> 8756000, '-1,234' -> -1234.0.
    Returns None for '', 'N/A', 'TBA', 'pending', ... i.e. "not released yet".
    '''
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if pd.isna(value) else float(value)
    s : str = str(value).strip()
    if not s or s.lower() in ('n/a', 'na', 'nan', 'none', 'null', '-', '--', 'tba', 'tbd', 'pending', 'not released'):
        return None
    s = s.replace(',', '').replace('%', '').replace('−', '-').replace('+', '').strip()
    multiplier : float = 1.0
    suffix_match = re.match(r'^([-+]?[0-9]*\.?[0-9]+)\s*([kKmMbBtT])$', s)
    if suffix_match:
        s = suffix_match.group(1)
        multiplier = {'k' : 1e3, 'm' : 1e6, 'b' : 1e9, 't' : 1e12}[suffix_match.group(2).lower()]
    try:
        return float(s) * multiplier
    except ValueError:
        return None

def stable_calendar_id(region : str, event : str, calendar_item_timestamp_sec : int) -> int:
    '''
    The LLM has no OKX style numeric calendarId, so derive a stable one from the event identity.
    Deterministic => the same event keeps the same id across polls and daily refreshes.
    '''
    digest = hashlib.sha1(f"{region}|{event}|{calendar_item_timestamp_sec}".encode('utf-8')).hexdigest()
    return int(digest[:12], 16)

def classify_ecovents_metric(
                                actual : Any,
                                previous : Any,
                                forecast : Any,
                                event_code : Optional[str],
                                event_posneg_map : Dict[str, Any]
    ) -> str:
    '''
    Deviations, both intentional:
      - None / NaN inputs short circuit to '' (the OKX version would classify a NaN
        'actual' as 'bearish' for a mapped event_code).
      - a 0 value short circuits to ''. Same outcome the OKX version had, because
        `if actual and forecast and previous` is falsy for 0.
    '''
    actual = parse_metric_number(actual)
    previous = parse_metric_number(previous)
    forecast = parse_metric_number(forecast)

    if not actual or not forecast or not previous or not event_code or event_code not in event_posneg_map:
        return ""

    event_pos_neg = event_posneg_map[event_code]
    if event_pos_neg == EconomicCalendarEventPosNeg.SMALLER_BETTER: # Example Core CPI
        if actual<previous:
            if actual<forecast:
                return 'bullish'
            elif actual==forecast:
                return 'bullish'
            else:
                # actual>forecast
                return 'bearish'
        elif actual==previous:
            if actual<forecast:
                return 'bullish'
            elif actual==forecast:
                return 'neutral'
            else:
                # actual>forecast
                return 'bearish'
        else:
            if actual<forecast:
                return 'neutral' # neutral or bearish? Debatable
            elif actual==forecast:
                return 'bearish'
            else:
                # actual>forecast
                return 'bearish'
    elif event_pos_neg == EconomicCalendarEventPosNeg.BIGGER_BETTER: # Example GDP
        if actual>previous:
            if actual>forecast:
                return 'bullish'
            elif actual==forecast:
                return 'bullish'
            else:
                # actual<forecast
                return 'bearish'
        elif actual==previous:
            if actual>forecast:
                return 'bullish'
            elif actual==forecast:
                return 'neutral'
            else:
                # actual<forecast
                return 'bearish'
        else:
            if actual>forecast:
                return 'neutral' # neutral or bearish? Debatable
            elif actual==forecast:
                return 'bearish'
            else:
                # actual<forecast
                return 'bearish'

    return ""

def map_event_code(
        event_name : Any,
        event_name_map : Dict[str, str],
        event_name_regex_map : Dict[str, str]
    ) -> Optional[str]:
    event_code : Optional[str] = None
    if event_name is None:
        return None
    event_name = str(event_name)
    if event_name in event_name_map:
        event_code = event_name_map[event_name]
    if not event_code:
        for expr in event_name_regex_map:
            regex = re.compile(expr, re.IGNORECASE)
            match = regex.search(event_name)
            if match:
                event_code = event_name_regex_map[expr]
    return event_code

def reset_usage_if_new_day() -> None:
    today : str = local_now().date().isoformat()
    usage : Dict[str, Any] = param['usage']
    if usage['day'] != today:
        if usage['day'] is not None:
            logger.info(f"LLM usage for {usage['day']}: calls={usage['calls']:,} input_tokens={usage['input_tokens']:,} output_tokens={usage['output_tokens']:,} est_cost=${estimate_cost_usd():.4f}")
        usage['calls'] = 0
        usage['input_tokens'] = 0
        usage['output_tokens'] = 0
        usage['day'] = today

def estimate_cost_usd() -> float:
    return (
        param['usage']['input_tokens'] / 1_000_000.0 * param['llm']['cost_per_1m_input_tokens']
        + param['usage']['output_tokens'] / 1_000_000.0 * param['llm']['cost_per_1m_output_tokens']
    )

def llm_calls_left() -> bool:
    reset_usage_if_new_day()
    if param['dry_run']:
        return True
    return int(param['usage']['calls']) < int(param['llm']['max_calls_per_day'])

def parse_json_response(content : str) -> Dict[str, Any]:
    '''Models sometimes wrap JSON in ```json fences or add a preamble. Dig the object out.'''
    if not content:
        raise ValueError("empty LLM response")
    text : str = str(content).strip()
    fence = re.search(r'```(?:json)?\s*(.*?)```', text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith('{'):
        start = text.find('{')
        end = text.rfind('}')
        if start >= 0 and end > start:
            text = text[start:end+1]
    return json.loads(text)

def llm_chat(system_prompt : str, user_prompt : str, label : str = 'calendar') -> Dict[str, Any]:
    '''
    POST {base_url}/chat/completions (OpenAI compatible). Returns the parsed JSON object.
    Retries 429/5xx/network errors with exponential backoff and falls back to no
    response_format when an endpoint rejects json mode.
    '''
    if param['dry_run']:
        raise RuntimeError("llm_chat must not be called with --dry_run Y")

    url : str = str(param['llm']['base_url']).rstrip('/') + '/chat/completions'
    headers : Dict[str, str] = {
        'Authorization' : f"Bearer {param['llm']['apikey']}",
        'Content-Type' : 'application/json'
    }
    payload : Dict[str, Any] = {
        'model' : param['llm']['model_id'],
        'messages' : [
            {'role' : 'system', 'content' : system_prompt},
            {'role' : 'user', 'content' : user_prompt}
        ],
        'temperature' : param['llm']['temperature'],
        'max_tokens' : param['llm']['max_tokens'],
        'stream' : False
    }
    if param['llm']['json_mode']:
        payload['response_format'] = {'type' : 'json_object'}

    attempts : int = max(1, int(param['llm']['max_retries']) + 1)
    last_err : Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        if not llm_calls_left():
            raise RuntimeError(f"LLM daily call cap reached ({param['llm']['max_calls_per_day']})")
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=param['llm']['timeout_sec'])

            if response.status_code in (400, 404, 422) and 'response_format' in payload and 'response_format' in response.text:
                logger.warning(f"[{label}] endpoint rejected response_format=json_object, retrying without json mode")
                payload.pop('response_format', None)
                continue
            if response.status_code >= 400:
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:400]}")

            data : Dict[str, Any] = response.json()
            usage : Dict[str, Any] = data.get('usage') or {}
            input_tokens : int = int(usage.get('prompt_tokens') or 0)
            output_tokens : int = int(usage.get('completion_tokens') or 0)

            param['usage']['calls'] += 1
            param['usage']['input_tokens'] += input_tokens
            param['usage']['output_tokens'] += output_tokens

            content : str = str(((data.get('choices') or [{}])[0].get('message') or {}).get('content') or '')
            parsed : Dict[str, Any] = parse_json_response(content)

            logger.info(
                f"[{label}] llm ok attempt {attempt}/{attempts} tokens in={input_tokens:,} out={output_tokens:,} "
                f"| day calls={param['usage']['calls']:,} in={param['usage']['input_tokens']:,} "
                f"out={param['usage']['output_tokens']:,} est_cost=${estimate_cost_usd():.4f}"
            )
            return parsed

        except Exception as llm_err:
            last_err = llm_err
            logger.warning(f"[{label}] llm attempt {attempt}/{attempts} failed: {llm_err}")
            if attempt < attempts:
                time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"[{label}] LLM call failed after {attempts} attempts: {last_err}")

def build_calendar_messages(
        dt_start : datetime,
        dt_end : datetime,
        regions : List[str],
        importance : str = 'high'
    ) -> Tuple[str, str]:
    tz_name : str = param['timezone']
    canonical_event_names : str = ', '.join(EVENT_NAME_MAP.keys())
    system_prompt : str = (
        "You are a deterministic economic calendar data feed. Reply with STRICT JSON only - no prose, "
        "no markdown fences. Never invent an event: if you are not confident a release is scheduled in "
        "the requested window, omit it. Never fill an 'actual' value that has not been officially released."
    )
    user_prompt : str = f"""Return the {importance} impact scheduled economic events.

WINDOW (inclusive): {dt_start.strftime('%Y-%m-%d %H:%M:%S')} .. {dt_end.strftime('%Y-%m-%d %H:%M:%S')} local time ({tz_name})
REGIONS: {', '.join(regions)}

Reply EXACTLY this schema:
{{"events":[{{"region":"united_states","category":"Inflation Rate","event":"Core Inflation Rate MoM","datetime":"2026-12-15 13:30:00","actual":"","forecast":"0.3","previous":"0.2","importance":3,"ccy":"USD","unit":"%","refDate":""}}]}}

Rules:
1. 'datetime' is local wall clock time in {tz_name}, format YYYY-MM-DD HH:MM:SS.
2. 'actual' is the officially released value, or "" when the print has not happened yet. Never guess it.
3. 'forecast' and 'previous' are the published consensus / prior values, or "" when unknown.
4. Numbers as plain values ('0.3', '303K', '8.756M'); keep % / K / M / B suffixes and put the unit in 'unit'.
5. 'importance' is always 3 (high impact) in this feed.
6. 'ccy' is the currency code (USD, CNY).
7. Use these canonical event names whenever the release matches:
   {canonical_event_names}
8. You may add other high impact events, but only ones genuinely scheduled inside the window.
9. Return {{"events": []}} when nothing is scheduled."""
    return system_prompt, user_prompt

def build_actuals_messages(pending_rows : pd.DataFrame, now_local : datetime) -> Tuple[str, str]:
    tz_name : str = param['timezone']
    event_lines : List[str] = []
    for _, row in pending_rows.iterrows():
        forecast = '' if pd.isna(row.get('forecast')) else row.get('forecast')
        previous = '' if pd.isna(row.get('previous')) else row.get('previous')
        unit = '' if pd.isna(row.get('unit')) else row.get('unit')
        event_lines.append(f"- {row.get('region')} | {row.get('event')} | scheduled {row.get('datetime')} | forecast {forecast} {unit} | previous {previous}")
    system_prompt : str = (
        "You are a deterministic economic calendar data feed. Reply with STRICT JSON only - no prose, "
        "no markdown fences. Report only officially released values. If a value is not released yet, "
        'return "" for it. Never guess.'
    )
    user_prompt : str = f"""Current time: {now_local.strftime('%Y-%m-%d %H:%M:%S')} ({tz_name}).
The events below are due. For each one return the officially released 'actual' value.

Reply EXACTLY this schema:
{{"actuals":[{{"region":"united_states","event":"Non Farm Payrolls","datetime":"2026-12-04 21:30:00","actual":"227K"}}]}}

Rules:
1. 'datetime' must echo the scheduled datetime exactly as given below.
2. 'actual' is the released headline number (keep % / K / M / B suffix), or "" when not released yet.
3. Omit an event entirely only if you are certain it was cancelled / postponed.

Events:
{chr(10).join(event_lines)}"""
    return system_prompt, user_prompt

def normalize_region(region : Any) -> str:
    key : str = re.sub(r'\s+', ' ', str(region or '').strip().lower())
    return REGION_MAP.get(key, key.replace(' ', '_'))

def dry_run_fixture_events(regions : List[str]) -> List[Dict[str, Any]]:
    '''
    Deterministic fixture used by --dry_run Y: one already released event (so pos_neg gets
    classified), one due-now event (exercises the fast poll path) and one future event.
    '''
    now : datetime = local_now()
    released_at : datetime = (now - timedelta(hours=3)).replace(minute=30, second=0, microsecond=0)
    pending_at : datetime = (now - timedelta(minutes=1)).replace(second=0, microsecond=0)
    events : List[Dict[str, Any]] = []
    if 'united_states' in regions:
        events.extend([
            {
                'region' : 'united_states', 'category' : 'Inflation Rate', 'event' : 'Core PCE Price Index MoM',
                'datetime' : released_at.strftime('%Y-%m-%d %H:%M:%S'),
                'actual' : '0.1', 'forecast' : '0.3', 'previous' : '0.2',
                'importance' : 3, 'ccy' : 'USD', 'unit' : '%', 'refDate' : ''
            },
            {
                'region' : 'united_states', 'category' : 'Interest Rate', 'event' : 'Fed Interest Rate Decision',
                'datetime' : pending_at.strftime('%Y-%m-%d %H:%M:%S'),
                'actual' : '', 'forecast' : '4.25', 'previous' : '4.50',
                'importance' : 3, 'ccy' : 'USD', 'unit' : '%', 'refDate' : ''
            },
            {
                'region' : 'united_states', 'category' : 'Interest Rate', 'event' : 'Fed Chair Powell Speech',
                'datetime' : (now + timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S'),
                'actual' : '', 'forecast' : '', 'previous' : '',
                'importance' : 3, 'ccy' : 'USD', 'unit' : '', 'refDate' : ''
            },
        ])
    if 'china' in regions:
        events.append({
            'region' : 'china', 'category' : 'Business Confidence', 'event' : 'NBS Manufacturing PMI',
            'datetime' : (now - timedelta(days=2)).strftime('%Y-%m-%d %H:%M:%S'),
            'actual' : '50.8', 'forecast' : '49.9', 'previous' : '49.1',
            'importance' : 3, 'ccy' : 'CNY', 'unit' : '', 'refDate' : ''
        })
    return events

def normalize_calendar_events(raw_events : List[Dict[str, Any]]) -> pd.DataFrame:
    '''Turns the LLM answer into the exact OKX era csv schema (CALENDAR_COLUMNS).'''
    rows : List[Dict[str, Any]] = []
    seen_keys = set()

    for raw in (raw_events or []):
        if not isinstance(raw, dict):
            continue

        event : str = str(raw.get('event') or '').strip()
        raw_datetime = raw.get('datetime') if raw.get('datetime') else raw.get('date')
        dt_local : Optional[datetime] = parse_event_datetime(raw_datetime)
        if not event or dt_local is None:
            logger.warning(f"Skipping malformed calendar item: {raw}")
            continue

        region : str = normalize_region(raw.get('region'))
        ts_sec : int = to_local_timestamp_sec(dt_local)
        key = (region, event, ts_sec)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        event_code : Optional[str] = resolve_event_code(region, event)
        actual : Optional[float] = parse_metric_number(raw.get('actual'))
        forecast : Optional[float] = parse_metric_number(raw.get('forecast'))
        previous : Optional[float] = parse_metric_number(raw.get('previous'))
        importance_value : Optional[float] = parse_metric_number(raw.get('importance'))

        raw_calendar_id : str = str(raw.get('calendarId') or '').strip()
        calendar_id : int = int(raw_calendar_id) if raw_calendar_id.isdigit() else stable_calendar_id(region, event, ts_sec)

        rows.append({
            'region' : region,
            'calendarId' : calendar_id,
            'category' : str(raw.get('category') or '').strip(),
            'event' : event,
            'event_code' : event_code or '',
            'datetime' : dt_local.strftime('%Y-%m-%d %H:%M:%S'),
            'actual' : actual,
            'forecast' : forecast,
            'previous' : previous,
            'pos_neg' : classify_ecovents_metric(actual, previous, forecast, event_code, EVENT_POSNEG_MAP),
            'calendar_item_timestamp_ms' : ts_sec * 1000,
            'calendar_item_timestamp_sec' : ts_sec,
            'refDate' : str(raw.get('refDate') or '').strip(),
            'importance' : int(importance_value) if importance_value is not None else 3,
            'ccy' : str(raw.get('ccy') or '').strip().upper(),
            'unit' : str(raw.get('unit') or '').strip(),
            'source' : param['source'],
            'year' : dt_local.year,
            'month' : dt_local.month,
            'day' : dt_local.day,
            'hour' : dt_local.hour,
            'minute' : dt_local.minute,
        })

    pd_calendars = pd.DataFrame(rows, columns=CALENDAR_COLUMNS)
    logger.info(f"Normalized {pd_calendars.shape[0]} calendar items from {len(raw_events or [])} raw items")
    return pd_calendars

def fetch_calendar_from_llm(
        dt_start : datetime,
        dt_end : datetime,
        regions : List[str],
        importance : str = 'high'
    ) -> pd.DataFrame:
    '''Long windows are sliced into --llm_max_days_per_call chunks so the JSON stays parseable.'''
    if param['dry_run']:
        logger.info(f"[dry_run] calendar {dt_start.strftime('%Y-%m-%d')}..{dt_end.strftime('%Y-%m-%d')} regions={regions}")
        return normalize_calendar_events(dry_run_fixture_events(regions))

    raw_events : List[Dict[str, Any]] = []
    chunk_start : datetime = dt_start.replace(microsecond=0)
    window_end : datetime = dt_end.replace(microsecond=0)
    max_days : int = max(1, int(param['llm']['max_days_per_call']))

    while chunk_start < window_end:
        chunk_end : datetime = min(chunk_start + timedelta(days=max_days), window_end)
        system_prompt, user_prompt = build_calendar_messages(chunk_start, chunk_end, regions, importance)
        label : str = f"calendar {chunk_start.strftime('%Y-%m-%d')}..{chunk_end.strftime('%Y-%m-%d')}"

        obj : Dict[str, Any] = llm_chat(system_prompt, user_prompt, label=label)
        chunk_events : List[Dict[str, Any]] = obj.get('events') or []
        logger.info(f"{label}: LLM returned {len(chunk_events)} events")
        raw_events.extend(chunk_events)
        chunk_start = chunk_end

    return normalize_calendar_events(raw_events)

def fetch_actuals_from_llm(pending_rows : pd.DataFrame, now_local : datetime) -> List[Dict[str, Any]]:
    if pending_rows is None or pending_rows.shape[0] == 0:
        return []

    if param['dry_run']:
        released : List[Dict[str, Any]] = []
        for _, row in pending_rows.iterrows():
            released.append({
                'region' : row['region'],
                'event' : row['event'],
                'datetime' : row['datetime'],
                'actual' : '4.25'
            })
        return released

    system_prompt, user_prompt = build_actuals_messages(pending_rows, now_local)
    label : str = f"actuals x{pending_rows.shape[0]}"
    obj : Dict[str, Any] = llm_chat(system_prompt, user_prompt, label=label)
    actuals : List[Dict[str, Any]] = obj.get('actuals') or obj.get('events') or []
    logger.info(f"{label}: LLM returned {len(actuals)} actuals")
    return [item for item in actuals if isinstance(item, dict)]

''' ---------------------------------------------------------------------------------------
TradingView economic calendar: primary source. Free, keyless, and it carries what the LLM
could only guess - exact print time (UTC ISO), actual, forecast/consensus, previous.
Undocumented endpoint behind their public widget, so it is treated defensively: retries,
client side importance filter, and FRED guard rails on top.
--------------------------------------------------------------------------------------- '''

def to_utc_iso_z(dt_local : datetime) -> str:
    '''Naive local datetime -> the '2026-12-01T01:45:00.000Z' form the endpoint expects.'''
    return local_timezone().localize(dt_local).astimezone(pytz.UTC).strftime('%Y-%m-%dT%H:%M:%S.000Z')

def tv_countries(regions : List[str]) -> str:
    codes : List[str] = []
    for region in regions:
        code = TV_COUNTRY_BY_REGION.get(normalize_region(region))
        if code and code not in codes:
            codes.append(code)
    return ','.join(codes)

def tv_http_get(params : Dict[str, Any], label : str) -> Dict[str, Any]:
    headers : Dict[str, str] = {
        'User-Agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
        'Origin' : 'https://www.tradingview.com',
        'Referer' : 'https://www.tradingview.com/economic-calendar/',
        'Accept' : 'application/json, text/plain, */*'
    }
    attempts : int = max(1, int(param['tv']['max_retries']) + 1)
    last_err : Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(param['tv']['base_url'], params=params, headers=headers, timeout=param['tv']['timeout_sec'])
            if response.status_code >= 400:
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:300]}")
            payload : Dict[str, Any] = response.json()
            if str(payload.get('status')) != 'ok':
                raise ValueError(f"unexpected payload status: {payload.get('status')}")
            return payload
        except Exception as tv_err:
            last_err = tv_err
            logger.warning(f"[{label}] tradingview attempt {attempt}/{attempts} failed: {tv_err}")
            if attempt < attempts:
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"[{label}] tradingview fetch failed after {attempts} attempts: {last_err}")

def resolve_event_code(region : str, *event_names : Any) -> Optional[str]:
    '''
    TradingView carries a display 'title' plus a longer 'indicator' name; some events (FOMC =
    plain 'Interest Rate') only make sense with the region. Try region-qualified, then the OKX
    name table, then the TradingView aliases.
    '''
    region_codes : Dict[str, str] = TV_REGION_SPECIFIC_EVENT_CODES.get(region, {})
    names : List[str] = [str(name).strip() for name in event_names if name]
    for name in names:
        code = region_codes.get(name.lower())
        if code:
            return code
    for name in names:
        code = map_event_code(name, EVENT_NAME_MAP, EVENT_NAME_REGEX_MAP)
        if code:
            return code
    for name in names:
        code = map_event_code(name, TV_EVENT_NAME_MAP, EVENT_NAME_REGEX_MAP)
        if code:
            return code
    return None

def normalize_tradingview_events(raw_events : List[Dict[str, Any]], min_importance : Optional[int] = None) -> pd.DataFrame:
    min_important : int = int(param['tv']['min_importance'] if min_importance is None else min_importance)
    rows : List[Dict[str, Any]] = []
    key_to_position : Dict[Tuple[str, str, int], int] = {}
    skipped_importance : int = 0

    for raw in (raw_events or []):
        if not isinstance(raw, dict):
            continue

        tv_importance = raw.get('importance')
        try:
            tv_importance = int(tv_importance)
        except (TypeError, ValueError):
            tv_importance = -1
        if tv_importance < min_important:
            skipped_importance += 1
            continue

        title : str = str(raw.get('title') or '').strip()
        indicator : str = str(raw.get('indicator') or '').strip()
        event : str = title or indicator
        dt_local : Optional[datetime] = parse_event_datetime(raw.get('date'))
        if not event or dt_local is None:
            logger.debug(f"Skipping malformed tradingview item: {raw.get('title')} {raw.get('date')}")
            continue

        region : str = normalize_region(raw.get('country'))
        ts_sec : int = to_local_timestamp_sec(dt_local)
        event_code : Optional[str] = resolve_event_code(region, title, indicator)

        actual : Optional[float] = parse_metric_number(raw.get('actualRaw') if raw.get('actualRaw') is not None else raw.get('actual'))
        forecast : Optional[float] = parse_metric_number(raw.get('forecastRaw') if raw.get('forecastRaw') is not None else raw.get('forecast'))
        previous : Optional[float] = parse_metric_number(raw.get('previousRaw') if raw.get('previousRaw') is not None else raw.get('previous'))

        ref_dt : Optional[datetime] = parse_event_datetime(raw.get('referenceDate'))
        ref_date = to_local_timestamp_sec(ref_dt) * 1000 if ref_dt is not None else None

        raw_id : str = str(raw.get('id') or '').strip()
        calendar_id : int = int(raw_id) if raw_id.isdigit() else stable_calendar_id(region, event, ts_sec)

        row : Dict[str, Any] = {
            'region' : region,
            'calendarId' : calendar_id,
            'category' : TV_CATEGORY_MAP.get(str(raw.get('category') or '').strip().lower(), str(raw.get('category') or '').strip()),
            'event' : event,
            'event_code' : event_code or '',
            'datetime' : dt_local.strftime('%Y-%m-%d %H:%M:%S'),
            'actual' : actual,
            'forecast' : forecast,
            'previous' : previous,
            'pos_neg' : classify_ecovents_metric(actual, previous, forecast, event_code, EVENT_POSNEG_MAP),
            'calendar_item_timestamp_ms' : ts_sec * 1000,
            'calendar_item_timestamp_sec' : ts_sec,
            'refDate' : ref_date,
            'importance' : TV_IMPORTANCE_TO_IMPORTANCE.get(tv_importance, 3),
            'ccy' : str(raw.get('currency') or '').strip().upper(),
            'unit' : str(raw.get('unit') or '').strip(),
            'source' : param['source'],
            'year' : dt_local.year,
            'month' : dt_local.month,
            'day' : dt_local.day,
            'hour' : dt_local.hour,
            'minute' : dt_local.minute
        }

        key = (region, event, ts_sec)
        if key in key_to_position:
            position : int = key_to_position[key]
            # the same release can arrive twice (e.g. Prel + Final rows) - prefer the one with an actual
            if pd.notna(row['actual']) and pd.isna(rows[position]['actual']):
                rows[position] = row
            continue
        key_to_position[key] = len(rows)
        rows.append(row)

    pd_calendars = pd.DataFrame(rows, columns=CALENDAR_COLUMNS)
    logger.info(f"TradingView: kept {pd_calendars.shape[0]} rows (importance >= {min_important}), skipped {skipped_importance} lower importance items")
    notify_tradingview_events(rows)

    return pd_calendars

def fetch_calendar_tradingview(dt_start : datetime, dt_end : datetime, regions : List[str]) -> pd.DataFrame:
    '''Long windows are sliced into --tv_max_days_per_call chunks (the endpoint ignores an importance filter).'''
    if param['dry_run']:
        logger.info(f"[dry_run] tradingview calendar {dt_start.strftime('%Y-%m-%d')}..{dt_end.strftime('%Y-%m-%d')} regions={regions}")
        return normalize_calendar_events(dry_run_fixture_events(regions))

    countries : str = tv_countries(regions)
    if not countries:
        logger.warning(f"No TradingView country mapping for regions {regions}")
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    raw_events : List[Dict[str, Any]] = []
    chunk_start : datetime = dt_start.replace(microsecond=0)
    window_end : datetime = dt_end.replace(microsecond=0)
    max_days : int = max(1, int(param['tv']['max_days_per_call']))

    while chunk_start < window_end:
        chunk_end : datetime = min(chunk_start + timedelta(days=max_days), window_end)
        label : str = f"tv {chunk_start.strftime('%Y-%m-%d')}..{chunk_end.strftime('%Y-%m-%d')}"
        payload = tv_http_get({
            'from' : to_utc_iso_z(chunk_start),
            'to' : to_utc_iso_z(chunk_end),
            'countries' : countries,
            'lang' : 'en'
        }, label)
        chunk_events : List[Dict[str, Any]] = payload.get('result') or []
        logger.info(f"{label}: {len(chunk_events)} raw events")
        raw_events.extend(chunk_events)
        chunk_start = chunk_end

    return normalize_tradingview_events(raw_events)

def fetch_actuals_tradingview(regions : List[str]) -> List[Dict[str, Any]]:
    '''Narrow window fetch used by the fast poll: only rows that just printed carry an actual.'''
    if param['dry_run']:
        return []

    countries : str = tv_countries(regions)
    if not countries:
        return []

    now_local : datetime = local_now()
    dt_start : datetime = now_local - timedelta(minutes=int(param['tv']['poll_lookback_min']))
    dt_end : datetime = now_local + timedelta(minutes=int(param['tv']['poll_lookahead_min']))

    payload = tv_http_get({
        'from' : to_utc_iso_z(dt_start),
        'to' : to_utc_iso_z(dt_end),
        'countries' : countries,
        'lang' : 'en'
    }, 'tv poll')

    pd_fresh : pd.DataFrame = normalize_tradingview_events(payload.get('result') or [])
    actuals : List[Dict[str, Any]] = []
    for _, row in pd_fresh.iterrows():
        if pd.isna(row['actual']):
            continue
        actuals.append({
            'region' : row['region'],
            'event' : row['event'],
            'datetime' : row['datetime'],
            'actual' : row['actual'],
            'forecast' : row['forecast'],
            'previous' : row['previous']
        })
    logger.info(f"tv poll: {len(actuals)} released row(s) between {dt_start.strftime('%H:%M')} and {dt_end.strftime('%H:%M')}")
    return actuals

''' ---------------------------------------------------------------------------------------
FRED guard rails: free, official, but date-only and no consensus. Used to assert that every
US release date FRED knows about actually landed in the csv (i.e. the primary source did not
silently drop an event), and optionally to plant a placeholder row for a genuine gap.
--------------------------------------------------------------------------------------- '''

def fred_http_get(path : str, params : Dict[str, Any], label : str) -> Dict[str, Any]:
    if not param['fred']['apikey']:
        raise RuntimeError("FRED guard needs --fred_apikey (free) or FRED_APIKEY in .env")

    query : Dict[str, Any] = dict(params)
    query['api_key'] = param['fred']['apikey']
    query['file_type'] = 'json'
    url : str = param['fred']['base_url'].rstrip('/') + path

    attempts : int = max(1, int(param['fred']['max_retries']) + 1)
    last_err : Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=query, timeout=param['fred']['timeout_sec'])
            if response.status_code >= 400:
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:300]}")
            return response.json()
        except Exception as fred_err:
            last_err = fred_err
            logger.warning(f"[{label}] FRED attempt {attempt}/{attempts} failed: {fred_err}")
            if attempt < attempts:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"[{label}] FRED call failed after {attempts} attempts: {last_err}")

def fetch_fred_release_map() -> Dict[int, str]:
    '''release_id -> event_code, resolved by release NAME so a wrong hardcoded id can never sneak in.'''
    payload : Dict[str, Any] = fred_http_get('/releases', {'limit' : 1000, 'order_by' : 'release_id', 'sort_order' : 'asc'}, 'fred releases')
    mapping : Dict[int, str] = {}
    for release in payload.get('releases') or []:
        name : str = str(release.get('name') or '').lower()
        release_id = release.get('id')
        if release_id is None:
            continue
        for pattern, event_code in FRED_RELEASE_NAME_PATTERNS.items():
            if pattern in name and int(release_id) not in mapping:
                mapping[int(release_id)] = event_code
    logger.info(f"FRED guard: mapped {len(mapping)} release id(s) -> {mapping}")
    return mapping

def build_fred_stub_row(date_str : str, event_code : str, release_name : str) -> Dict[str, Any]:
    '''FRED carries no time of day: stub at 12:30 UTC (08:30 ET) and mark it as a guess.'''
    dt_local : Optional[datetime] = parse_event_datetime(f"{date_str} 12:30:00")
    ts_sec : int = to_local_timestamp_sec(dt_local) if dt_local is not None else 0
    return {
        'region' : 'united_states',
        'calendarId' : stable_calendar_id('united_states', f"{release_name} (FRED guard)", ts_sec),
        'category' : 'FRED Guard',
        'event' : f"{release_name} (FRED guard)",
        'event_code' : event_code,
        'datetime' : dt_local.strftime('%Y-%m-%d %H:%M:%S') if dt_local is not None else '',
        'actual' : None,
        'forecast' : None,
        'previous' : None,
        'pos_neg' : '',
        'calendar_item_timestamp_ms' : ts_sec * 1000,
        'calendar_item_timestamp_sec' : ts_sec,
        'refDate' : None,
        'importance' : 3,
        'ccy' : 'USD',
        'unit' : '',
        'source' : 'fred_guard_no_time',
        'year' : dt_local.year if dt_local is not None else None,
        'month' : dt_local.month if dt_local is not None else None,
        'day' : dt_local.day if dt_local is not None else None,
        'hour' : dt_local.hour if dt_local is not None else None,
        'minute' : dt_local.minute if dt_local is not None else None
    }

def fred_guard_check(
        pd_calendars : Optional[pd.DataFrame],
        dt_start : datetime,
        dt_end : datetime
    ) -> Tuple[List[str], Optional[pd.DataFrame]]:
    '''Returns (gaps, stub rows). Never raises: a guard failure must not stop the feed.'''
    if not param['fred']['guard'] or not param['fred']['apikey'] or param['dry_run']:
        return [], None

    try:
        release_map : Optional[Dict[int, str]] = state.get('fred_release_map')
        if not release_map:
            release_map = fetch_fred_release_map()
            state['fred_release_map'] = release_map
    except Exception as fred_err:
        logger.warning(f"FRED guard skipped (release list failed): {fred_err}")
        return [], None

    if not release_map:
        logger.warning("FRED guard skipped: no FRED release name matched FRED_RELEASE_NAME_PATTERNS")
        return [], None

    try:
        payload : Dict[str, Any] = fred_http_get('/releases/dates', {
            'realtime_start' : dt_start.strftime('%Y-%m-%d'),
            'realtime_end' : dt_end.strftime('%Y-%m-%d'),
            'include_release_dates_with_no_data' : 'true',
            'limit' : 1000,
            'order_by' : 'release_date',
            'sort_order' : 'asc'
        }, 'fred release dates')
    except Exception as fred_err:
        logger.warning(f"FRED guard skipped (release dates failed): {fred_err}")
        return [], None

    present = set()
    if pd_calendars is not None and pd_calendars.shape[0] > 0:
        for _, row in pd_calendars.iterrows():
            present.add((str(row['event_code']), str(row['datetime'])[:10]))

    gaps : List[str] = []
    stub_rows : List[Dict[str, Any]] = []
    for item in payload.get('release_dates') or []:
        try:
            release_id : int = int(item.get('release_id'))
        except (TypeError, ValueError):
            continue
        event_code : Optional[str] = release_map.get(release_id)
        date_str : str = str(item.get('date') or '')
        if not event_code or not date_str or (event_code, date_str) in present:
            continue
        gap : str = f"{date_str} {item.get('release_name')} (release_id={release_id}) -> {event_code} missing from csv"
        gaps.append(gap)
        logger.warning(f"FRED GUARD GAP: {gap}")
        if param['fred']['stub_missing']:
            stub_rows.append(build_fred_stub_row(date_str, event_code, str(item.get('release_name') or '')))

    if gaps:
        logger.warning(f"FRED guard: {len(gaps)} gap(s) between {dt_start.strftime('%Y-%m-%d')} and {dt_end.strftime('%Y-%m-%d')}")
    else:
        logger.info(f"FRED guard: US release dates {dt_start.strftime('%Y-%m-%d')}..{dt_end.strftime('%Y-%m-%d')} all present")

    return gaps, (pd.DataFrame(stub_rows, columns=CALENDAR_COLUMNS) if stub_rows else None)

def calendar_key_series(pd_calendars : pd.DataFrame) -> pd.Series:
    '''Identity of a calendar row: region + event name + scheduled second. Used for merge/upsert.'''
    if pd_calendars is None or pd_calendars.shape[0] == 0:
        return pd.Series(dtype='object')
    ts_sec = pd.to_numeric(pd_calendars['calendar_item_timestamp_sec'], errors='coerce').fillna(-1).astype('int64')
    return pd_calendars['region'].astype(str) + '|' + pd_calendars['event'].astype(str) + '|' + ts_sec.astype(str)

def load_calendar_from_disk(export_csv_file_name : str) -> Optional[pd.DataFrame]:
    existing_csv : bool = os.path.isfile(export_csv_file_name)
    if not existing_csv:
        return None
    pd_calendars = pd.read_csv(export_csv_file_name)
    pd_calendars.drop(pd_calendars.columns[pd_calendars.columns.str.contains('unnamed', case=False)], axis=1, inplace=True)

    # A pre-existing OKX file has the dropped candle columns plus an index column; keep only what we write.
    for column in CALENDAR_COLUMNS:
        if column not in pd_calendars.columns:
            pd_calendars[column] = None
    pd_calendars = pd_calendars[CALENDAR_COLUMNS]

    for column in ['actual', 'forecast', 'previous', 'calendar_item_timestamp_ms', 'calendar_item_timestamp_sec', 'importance']:
        pd_calendars[column] = pd.to_numeric(pd_calendars[column], errors='coerce')
    return pd_calendars

def reclassify_calendars(pd_calendars : pd.DataFrame) -> pd.DataFrame:
    '''Remap event_code and re-run pos_neg classification, exactly like the OKX feed did on reload.'''
    if pd_calendars is None or pd_calendars.shape[0] == 0:
        return pd_calendars
    pd_calendars = pd_calendars.copy()

    # manual_events.txt rows carry no actual/forecast/previous and an explicit posneg,
    # so they must survive both the event_code remap and the reclassification untouched.
    is_manual = pd_calendars['event_code'].notna() & (pd_calendars['event_code'].astype(str) == 'manual_event')
    manual_pos_neg = pd_calendars.loc[is_manual, 'pos_neg'] if bool(is_manual.any()) else None

    # resolve_event_code knows the TradingView title aliases + the region qualified codes ('Interest
    # Rate' -> fed_interest_rate_decision for united_states), so a row whose code came from
    # TV_EVENT_NAME_MAP / TV_REGION_SPECIFIC_EVENT_CODES is not blanked on the next merge.
    pd_calendars['event_code'] = pd_calendars.apply(
        lambda rw : resolve_event_code(str(rw['region']), rw['event']) or '',
        axis=1
    )
    pd_calendars['pos_neg'] = pd_calendars.apply(
        lambda rw : classify_ecovents_metric(rw['actual'], rw['previous'], rw['forecast'], rw['event_code'], EVENT_POSNEG_MAP),
        axis=1
    )

    if manual_pos_neg is not None:
        pd_calendars.loc[is_manual, 'event_code'] = 'manual_event'
        pd_calendars.loc[is_manual, 'pos_neg'] = manual_pos_neg
    return pd_calendars

def write_calendar_to_disk(pd_calendars : pd.DataFrame, export_csv_file_name : str) -> None:
    full_path : str = export_csv_file_name if os.path.isabs(export_csv_file_name) else f"{parent_dir}\\{export_csv_file_name}"
    out : pd.DataFrame = pd_calendars.copy() if pd_calendars is not None else pd.DataFrame(columns=CALENDAR_COLUMNS)
    for column in CALENDAR_COLUMNS:
        if column not in out.columns:
            out[column] = None
    out = out[CALENDAR_COLUMNS]
    out = out.sort_values('calendar_item_timestamp_sec', kind='mergesort')
    tmp_path : str = full_path + '.tmp'
    out.to_csv(tmp_path, index=False)
    os.replace(tmp_path, full_path)
    logger.info(f"{out.shape[0]} calendar items written to {full_path}")

def get_pending_events(
        pd_calendars : pd.DataFrame,
        now_local : datetime,
        poll_window_sec : int
    ) -> pd.DataFrame:
    '''Released-looking rows: scheduled at/just before now, in the poll window, and still without an actual.'''
    if pd_calendars is None or pd_calendars.shape[0] == 0:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)
    ts_sec = pd.to_numeric(pd_calendars['calendar_item_timestamp_sec'], errors='coerce')
    actual_missing = pd.isna(pd.to_numeric(pd_calendars['actual'], errors='coerce'))
    now_sec : int = to_local_timestamp_sec(now_local)
    mask = actual_missing & (ts_sec <= now_sec) & (ts_sec >= now_sec - poll_window_sec)
    return pd_calendars[mask]

def upsert_calendars(
        pd_old : Optional[pd.DataFrame],
        pd_new : pd.DataFrame,
        window_start_sec : int,
        window_end_sec : int,
        reconcile : bool = True
    ) -> pd.DataFrame:
    '''
    Merge a fresh LLM answer into the on-disk history.

    - keys present on both sides are merged field by field so a fresh answer never blanks an
      'actual' we already captured during a fast poll,
    - when reconcile=True, historical rows inside the refreshed window that the LLM no longer
      returns (cancelled / rescheduled) are dropped,
    - history outside the window is always preserved.
    '''
    if pd_new is None or pd_new.shape[0] == 0:
        return pd_old if pd_old is not None else pd.DataFrame(columns=CALENDAR_COLUMNS)
    pd_new = pd_new.copy()
    pd_new['calendar_item_timestamp_sec'] = pd.to_numeric(pd_new['calendar_item_timestamp_sec'], errors='coerce')
    if pd_old is None or pd_old.shape[0] == 0:
        return pd_new.reset_index(drop=True)

    pd_old = pd_old.copy()
    pd_old['calendar_item_timestamp_sec'] = pd.to_numeric(pd_old['calendar_item_timestamp_sec'], errors='coerce')

    old_keys = calendar_key_series(pd_old)
    new_keys = calendar_key_series(pd_new)

    old_by_key = pd_old.set_index(old_keys)
    old_by_key = old_by_key[~old_by_key.index.duplicated(keep='last')]
    new_by_key = pd_new.set_index(new_keys)
    old_aligned = old_by_key.reindex(new_by_key.index)

    for column in MERGE_FILL_COLUMNS:
        if column not in new_by_key.columns:
            continue
        new_numeric = pd.to_numeric(new_by_key[column], errors='coerce')
        fill_mask = new_numeric.isna() & old_aligned[column].notna()
        if bool(fill_mask.any()):
            new_by_key.loc[fill_mask, column] = old_aligned.loc[fill_mask, column]

    # keep the calendarId we already published for this event
    if 'calendarId' in old_aligned.columns:
        keep_id = old_aligned['calendarId'].notna()
        if bool(keep_id.any()):
            new_by_key.loc[keep_id, 'calendarId'] = old_aligned.loc[keep_id, 'calendarId']

    kept_old = pd_old[~old_keys.isin(set(new_keys))]
    if reconcile and kept_old.shape[0] > 0:
        kept_ts = pd.to_numeric(kept_old['calendar_item_timestamp_sec'], errors='coerce')
        stale_mask = (kept_ts >= window_start_sec) & (kept_ts <= window_end_sec)
        if bool(stale_mask.any()):
            logger.info(f"Reconcile: dropping {int(stale_mask.sum())} stale rows inside the refreshed window")
        kept_old = kept_old[~stale_mask]

    merged = pd.concat([kept_old, new_by_key.reset_index(drop=True)], axis=0, ignore_index=True)
    merged['calendar_item_timestamp_sec'] = pd.to_numeric(merged['calendar_item_timestamp_sec'], errors='coerce')
    merged = merged.drop_duplicates(subset=['region', 'event', 'calendar_item_timestamp_sec'], keep='last')
    merged = merged.sort_values('calendar_item_timestamp_sec', kind='mergesort').reset_index(drop=True)
    return reclassify_calendars(merged)

def apply_actuals(
        pd_calendars : Optional[pd.DataFrame],
        actuals : List[Dict[str, Any]]
    ) -> Tuple[Optional[pd.DataFrame], int, List[Dict[str, Any]]]:
    '''Patch the released 'actual' onto matching rows (and re-derive pos_neg). Returns (frame, count, patched rows).'''
    if pd_calendars is None or pd_calendars.shape[0] == 0 or not actuals:
        return pd_calendars, 0, []

    pd_calendars = pd_calendars.copy()
    key_to_positions : Dict[str, int] = {key : position for position, key in enumerate(calendar_key_series(pd_calendars))}
    updated : int = 0
    patched_positions : List[int] = []

    for item in actuals:
        actual_value : Optional[float] = parse_metric_number(item.get('actual'))
        if actual_value is None:
            continue
        dt_local : Optional[datetime] = parse_event_datetime(item.get('datetime') if item.get('datetime') else item.get('date'))
        event : str = str(item.get('event') or '').strip()
        if dt_local is None or not event:
            continue
        region : str = normalize_region(item.get('region'))
        key : str = f"{region}|{event}|{to_local_timestamp_sec(dt_local)}"

        position : Optional[int] = key_to_positions.get(key)
        if position is None:
            logger.info(f"actuals: no scheduled row for {key}, ignored")
            continue
        pd_calendars.at[position, 'actual'] = actual_value
        for column in ('forecast', 'previous'):
            column_value : Optional[float] = parse_metric_number(item.get(column))
            if column_value is not None:
                pd_calendars.at[position, column] = column_value
        patched_positions.append(position)
        updated += 1

    patched_rows : List[Dict[str, Any]] = []
    if updated > 0:
        pd_calendars = reclassify_calendars(pd_calendars)
        patched_rows = pd_calendars.iloc[patched_positions].to_dict('records')
        logger.info(f"actuals: patched {updated} row(s)")
    return pd_calendars, updated, patched_rows

def load_manual_events(manul_event_file_name : str) -> pd.DataFrame:
    '''
    Same manual_events.txt format as the OKX feed: dt,timezone,region,desc,posneg
    e.g. 20250919 21:00:00,Asia/Hong_Kong,united_states,Trump-Xi call,bullish
    '''
    raw_events : List[Dict[str, Any]] = []
    posneg_by_key : Dict[str, str] = {}

    if not os.path.isfile(manul_event_file_name):
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    with open(manul_event_file_name, 'r') as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) < 5:
                logger.info(f"Line# {line_number} invalid format: {line}")
                continue
            try:
                dt_native : datetime = datetime.strptime(parts[0].strip(), '%Y%m%d %H:%M:%S')
                dt_local : datetime = _to_naive_local(pytz.timezone(parts[1].strip()).localize(dt_native))
                event : str = parts[3].strip()
                raw_events.append({
                    'region' : parts[2].strip(),
                    'category' : 'Manual',
                    'event' : event,
                    'datetime' : dt_local.strftime('%Y-%m-%d %H:%M:%S'),
                    'actual' : '', 'forecast' : '', 'previous' : '',
                    'importance' : 3, 'ccy' : '', 'unit' : '', 'refDate' : ''
                })
                posneg_by_key[f"{normalize_region(parts[2])}|{event}|{to_local_timestamp_sec(dt_local)}"] = parts[4].strip()
            except pytz.UnknownTimeZoneError:
                logger.error(f"Line# {line_number} Invalid timezone: {line}")
            except Exception as line_err:
                logger.error(f"Line# {line_number} line skipped on error: {line_err}")

    pd_manual : pd.DataFrame = normalize_calendar_events(raw_events)
    if pd_manual.shape[0] > 0:
        pd_manual['event_code'] = 'manual_event'
        pd_manual['pos_neg'] = [posneg_by_key.get(key, '') for key in calendar_key_series(pd_manual)]
    return pd_manual

def merge_manual_events(pd_calendars : Optional[pd.DataFrame], pd_manual : pd.DataFrame) -> Optional[pd.DataFrame]:
    if pd_manual is None or pd_manual.shape[0] == 0:
        return pd_calendars
    if pd_calendars is None or pd_calendars.shape[0] == 0:
        return pd_manual
    without_manual = pd_calendars[pd_calendars['event_code'] != 'manual_event']
    merged = pd.concat([without_manual, pd_manual], axis=0, ignore_index=True)
    merged = merged.drop_duplicates(subset=['region', 'event', 'calendar_item_timestamp_sec'], keep='last')
    return merged.sort_values('calendar_item_timestamp_sec', kind='mergesort').reset_index(drop=True)

def full_path(export_csv_file_name : str) -> str:
    return export_csv_file_name if os.path.isabs(export_csv_file_name) else f"{parent_dir}\\{export_csv_file_name}"

def export_file_name(mode : str) -> str:
    return param['archive_export_csv_file_name'] if mode == 'archive' else param['export_csv_file_name']

'''
In memory state: 'current' -> export_csv_file_name, 'archive' -> archive_export_csv_file_name,
'manual' -> parsed manual_events.txt. Both files are kept in sync by the fast poll.
'''
state : Dict[str, Any] = {'current' : None, 'archive' : None, 'manual' : None, 'fred_release_map' : None, 'notified' : {}}

def init_redis_client() -> Optional[StrictRedis]:
    '''Same manner as the legacy OKX feed: returns None (feed keeps running) when redis is unreachable.'''
    redis_client : StrictRedis = StrictRedis(
                    host = param['mds']['redis']['host'],
                    port = param['mds']['redis']['port'],
                    db = param['mds']['redis']['db'],
                    ssl = False
                )
    try:
        redis_client.keys()
    except ConnectionError as redis_conn_error:
        err_msg = f"Failed to connect to redis: {param['mds']['redis']['host']}, port: {param['mds']['redis']['port']}"
        logger.info(f"Failed to init redis connection. Will skip publishes to redis. {err_msg} {redis_conn_error}")
        redis_client = None # type: ignore

    return redis_client

def json_safe(value : Any) -> Any:
    '''pandas/numpy scalar -> plain json type (NaN / NaT / None -> None).'''
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, 'item'):
        return value.item()
    return value

def publish_calendars(
        pd_economic_calendars : pd.DataFrame,
        economic_calendars_topic : str,
        redis_client,
        ttl_ms : int = 1000*60*15
    ):
    '''
    Same payload shape the legacy OKX feed publishes (SET, json list,
    under the topic key - not PUBLISH), so strategy_executor.py::fetch_economic_events keeps working:
        'calendar_id', 'category', 'region', 'event', 'event_code', 'ccy', 'importance',
        'actual', 'forecast', 'previous', 'pos_neg', 'datetime', 'calendar_item_timestamp_ms',
        'calendar_item_timestamp_sec', 'source'
    '''
    if redis_client is None or pd_economic_calendars is None or pd_economic_calendars.shape[0] == 0:
        return

    current_economic_calendars : List[Dict[str, Any]] = []
    for row_index, row in pd_economic_calendars.iterrows():
        current_economic_calendars.append({
            'calendar_id' : json_safe(row['calendarId']),
            'category' : json_safe(row['category']),
            'region' : json_safe(row['region']),
            'event' : json_safe(row['event']),
            'event_code' : json_safe(row['event_code']),

            'ccy' : json_safe(row['ccy']),
            'importance' : json_safe(row['importance']),

            'actual' : json_safe(row['actual']),
            'forecast' : json_safe(row['forecast']),
            'previous' : json_safe(row['previous']),

            'pos_neg' : json_safe(row['pos_neg']),

            'datetime' : str(row['datetime']), # 'datetime' column is already the naive '%Y-%m-%d %H:%M:%S' string
            'calendar_item_timestamp_ms' : int(json_safe(row['calendar_item_timestamp_ms']) or 0),
            'calendar_item_timestamp_sec' : int(json_safe(row['calendar_item_timestamp_sec']) or 0),
            'source' : json_safe(row['source'])
        })
    redis_client.set(name=economic_calendars_topic, value=json.dumps(current_economic_calendars), ex=int(ttl_ms/1000))

def publish_calendars_to_redis(redis_client) -> None:
    '''
    Fullset (archive file, US + CN) -> full_economic_calendars_topic, read by strategy_executor.
    'current' window (+/- num_intervals_current_ecoevents hours around now) -> current_economic_calendars_topic.
    Called once per loop pass, so the redis TTL is refreshed before it expires (loop idles <= idle_scan_interval_sec).
    '''
    if redis_client is None:
        return

    full_economic_calendars_topic : Optional[str] = param['mds']['topics']['full_economic_calendars_topic']
    pd_full : Optional[pd.DataFrame] = state['archive'] if state['archive'] is not None else state['current']
    if not full_economic_calendars_topic:
        logger.info('full_economic_calendars_topic not specified, not published to redis')
    elif pd_full is not None and pd_full.shape[0] > 0:
        # Only the configured archive window goes to redis: the csv keeps a much longer history
        # strategy_executor only ever looks at a window around 'now'.
        now_timestamp_ms : int = to_local_timestamp_sec(local_now()) * 1000
        lookback_ms : int = 1000*60*60*24*int(param['archive_lookback_days'])
        lookahead_ms : int = 1000*60*60*24*int(param['archive_lookahead_days'])
        ts_full = pd.to_numeric(pd_full['calendar_item_timestamp_ms'], errors='coerce')
        pd_full_window : pd.DataFrame = pd_full[
            (ts_full >= now_timestamp_ms - lookback_ms) & (ts_full <= now_timestamp_ms + lookahead_ms)
        ]
        if pd_full_window.shape[0] > 0:
            publish_calendars(pd_full_window, full_economic_calendars_topic, redis_client, param['mds']['redis']['ttl_ms'])
            logger.info(f"Published calendars (Fullset) to redis under topic: {full_economic_calendars_topic}. #rows: {pd_full_window.shape[0]} (of {pd_full.shape[0]} in the csv)")
        else:
            logger.info('No calendar row inside the archive window, nothing published to redis')

    current_economic_calendars_topic : Optional[str] = param['mds']['topics']['current_economic_calendars_topic']
    if not current_economic_calendars_topic:
        return
    pd_current_source : Optional[pd.DataFrame] = state['current']
    if pd_current_source is None or pd_current_source.shape[0] == 0:
        logger.info('No current event.')
        return

    num_intervals_current_ecoevents_ms : int = 1000*60*60*int(param['num_intervals_current_ecoevents'])
    # 'to_local_timestamp_sec' keeps this consistent with the UTC-epoch 'calendar_item_timestamp_ms' column.
    now_timestamp_ms : int = to_local_timestamp_sec(local_now()) * 1000
    ts_ms = pd.to_numeric(pd_current_source['calendar_item_timestamp_ms'], errors='coerce')
    pd_current_economic_calendars : pd.DataFrame = pd_current_source[
        (ts_ms >= now_timestamp_ms - num_intervals_current_ecoevents_ms)
        & (ts_ms <= now_timestamp_ms + num_intervals_current_ecoevents_ms)
    ]
    if pd_current_economic_calendars.shape[0] > 0:
        publish_calendars(pd_current_economic_calendars, current_economic_calendars_topic, redis_client, param['mds']['redis']['ttl_ms'])
        logger.info(f"Published calendars (Current) to redis under topic: {current_economic_calendars_topic}. #rows: {pd_current_economic_calendars.shape[0]}")
    else:
        logger.info('No current event.')

def notify_economic_prints(patched_rows : List[Dict[str, Any]]) -> None:
    '''
    #econprint notification, dispatched the moment an 'actual' lands (apply_actuals), exactly like
    the legacy OKX feed did on a clock match - but only when there is a real value to report.
    Skipped on --dry_run Y (the offline fixture must never ping Slack) and deduped per event key, so the
    'archive' + 'current' double patch in poll_pending_events sends one message per print.
    '''
    if param['dry_run'] or not param['enable_notifications'] or not patched_rows:
        return

    notification_params : Dict[str, Any] = param['notification']
    notified : Dict[str, int] = state.setdefault('notified', {})
    now_sec : int = to_local_timestamp_sec(local_now())
    for old_key in [key for key, ts in notified.items() if now_sec - int(ts) > 24*60*60]:
        notified.pop(old_key, None)

    for row in patched_rows:
        ts_sec : int = int(json_safe(row.get('calendar_item_timestamp_sec')) or 0)
        row_key : str = f"{row.get('region')}|{row.get('event')}|{ts_sec}"
        if row_key in notified:
            continue
        notified[row_key] = now_sec

        event_code : str = str(json_safe(row.get('event_code')) or '')
        pos_neg : str = str(json_safe(row.get('pos_neg')) or '')
        region : str = str(json_safe(row.get('region')) or '')
        event : str = str(json_safe(row.get('event')) or '')

        # Mapped (blocking) events go out at CRITICAL, the rest at INFO - same split as the legacy OKX websocket feed.
        notification_log_level : LogLevel = LogLevel.CRITICAL if event_code else LogLevel.INFO
        economic_calendar_message_title : str = " ".join(f"#econprint {param['current_filename']} {param['instance_name']} {region} {event_code if event_code else event} {pos_neg}".split())
        economic_calendar_data : Dict[str, Any] = {
            'region' : region,
            'category' : json_safe(row.get('category')),
            'event' : event,
            'event_code' : event_code,
            'ccy' : json_safe(row.get('ccy')),
            'datetime' : str(json_safe(row.get('datetime')) or ''),
            'calendar_item_timestamp_ms' : json_safe(row.get('calendar_item_timestamp_ms')),
            'actual' : json_safe(row.get('actual')),
            'forecast' : json_safe(row.get('forecast')),
            'previous' : json_safe(row.get('previous')),
            'unit' : json_safe(row.get('unit')),
            'importance' : json_safe(row.get('importance')),
            'pos_neg' : pos_neg,
            'source' : json_safe(row.get('source')),
            'delay_sec' : now_sec - ts_sec
        }

        logger.info(f"Dispatched notification {economic_calendar_message_title} {economic_calendar_data}")
        dispatch_notification(
            title=economic_calendar_message_title,
            message=economic_calendar_data,
            footer=param['notification']['footer'],
            params=notification_params,
            log_level=notification_log_level,
            logger=logger
        )


def notify_tradingview_events(rows : List[Dict[str, Any]]) -> None:
    if param['dry_run'] or not param['enable_notifications'] or not rows:
        return

    notification_params : Dict[str, Any] = param['notification']
    notified : Dict[str, int] = state.setdefault('notified', {})
    now_sec : int = to_local_timestamp_sec(local_now())
    for old_key in [key for key, ts in notified.items() if now_sec - int(ts) > 24*60*60]:
        notified.pop(old_key, None)

    for row in rows:
        ts_sec : int = int(json_safe(row.get('calendar_item_timestamp_sec')) or 0)
        row_key : str = f"tvevent|{row.get('region')}|{row.get('event')}|{ts_sec}"
        if row_key in notified:
            continue
        notified[row_key] = now_sec

        region : str = str(json_safe(row.get('region')) or '')
        event : str = str(json_safe(row.get('event')) or '')
        event_code : str = str(json_safe(row.get('event_code')) or '')
        pos_neg : str = str(json_safe(row.get('pos_neg')) or '')

        # Mapped (blocking) events go out at CRITICAL, the rest at INFO - same split as #econprint.
        notification_log_level : LogLevel = LogLevel.CRITICAL if event_code else LogLevel.INFO
        economic_calendar_message_title : str = " ".join(f"{param['instance_name']} {region} {event_code if event_code else event} {pos_neg}".split())
        economic_calendar_data : Dict[str, Any] = {key : json_safe(value) for key, value in row.items()}

        logger.info(f"Dispatched notification {economic_calendar_message_title} {economic_calendar_data}")
        dispatch_notification(
            title=economic_calendar_message_title,
            message=economic_calendar_data,
            footer=notification_params['footer'],
            params=notification_params,
            log_level=notification_log_level,
            logger=logger
        )


def resolve_credentials() -> None:
    '''
    Same credential handling as the legacy OKX economic calendar feed (args or .env, then optional AWS KMS
    decrypt) - but only enforced when that source is actually used: the TradingView primary needs no key.
    '''
    apikey_required : bool = (param['calendar_source'] == 'llm') or bool(param['llm_fallback'])

    load_dotenv() # cheap, and picks up FRED_APIKEY for the guard rail
    if not param['llm']['apikey']:
        param['llm']['apikey'] = os.getenv('LLM_APIKEY') or os.getenv('APIKEY')
    if not param['llm']['base_url']:
        param['llm']['base_url'] = os.getenv('LLM_BASE_URL')
    if not param['llm']['model_id']:
        param['llm']['model_id'] = os.getenv('LLM_MODEL_ID')
    if not param['fred']['apikey']:
        param['fred']['apikey'] = os.getenv('FRED_APIKEY')

    if apikey_required and not param['llm']['apikey']:
        raise RuntimeError("calendar_source=llm (or llm_fallback=Y) needs --llm_apikey or LLM_APIKEY in .env")
    if apikey_required and not param['llm']['base_url']:
        raise RuntimeError("No LLM base_url. Pass --llm_base_url or set LLM_BASE_URL in .env")

    if param['encrypt_decrypt_with_aws_kms']:
        aws_kms_key_id = param['aws_kms_key_id'] or os.getenv('AWS_KMS_KEY_ID')
        if not aws_kms_key_id:
            raise RuntimeError("--encrypt_decrypt_with_aws_kms Y requires --aws_kms_key_id or AWS_KMS_KEY_ID")
        aws_kms = AwsKmsUtil(key_id=aws_kms_key_id, profile_name=None)
        if param['llm']['apikey']:
            param['llm']['apikey'] = aws_kms.decrypt(str(param['llm']['apikey']).encode())
        if param['fred']['apikey']:
            param['fred']['apikey'] = aws_kms.decrypt(str(param['fred']['apikey']).encode())

    logger.info(
        f"source={param['calendar_source']} llm_model={param['llm']['model_id']} "
        f"llm_apikey_set={bool(param['llm']['apikey'])} llm_fallback={param['llm_fallback']} "
        f"fred_guard={param['fred']['guard']} fred_apikey_set={bool(param['fred']['apikey'])}"
    )

def refresh_calendar(mode : str) -> None:
    '''Daily full refresh of one file (mode 'current' or 'archive').'''
    now_local : datetime = local_now()

    if mode == 'archive':
        regions : List[str] = [normalize_region(region) for region in param['archive_regions']]
        lookback_days : int = param['archive_lookback_days']
        lookahead_days : int = param['archive_lookahead_days']
    else:
        regions = [normalize_region(region) for region in param['regions']]
        lookback_days = param['lookback_days']
        lookahead_days = param['lookahead_days']

    dt_start : datetime = (now_local - timedelta(days=lookback_days)).replace(hour=0, minute=0, second=0, microsecond=0)
    dt_end : datetime = (now_local + timedelta(days=lookahead_days)).replace(hour=23, minute=59, second=59, microsecond=0)
    file_name : str = export_file_name(mode)
    started_ms : int = int(time.time() * 1000)

    logger.info(f"[{mode}] refresh window {dt_start.strftime('%Y-%m-%d %H:%M')} .. {dt_end.strftime('%Y-%m-%d %H:%M')} regions={regions}")

    if param['calendar_source'] == 'llm':
        pd_new : pd.DataFrame = fetch_calendar_from_llm(dt_start, dt_end, regions)
    else:
        pd_new = fetch_calendar_tradingview(dt_start, dt_end, regions)
        if pd_new.shape[0] == 0 and param['llm_fallback']:
            logger.warning(f"[{mode}] primary source returned 0 rows, falling back to the LLM")
            pd_new = fetch_calendar_from_llm(dt_start, dt_end, regions)
    if pd_new is None or pd_new.shape[0] == 0:
        logger.warning(f"[{mode}] source returned 0 rows - keeping the existing csv untouched (reconcile skipped)")
        return

    pd_old : Optional[pd.DataFrame] = load_calendar_from_disk(full_path(file_name))
    pd_merged : pd.DataFrame = upsert_calendars(
        pd_old,
        pd_new,
        to_local_timestamp_sec(dt_start),
        to_local_timestamp_sec(dt_end),
        reconcile=True
    )
    pd_merged = merge_manual_events(pd_merged, state['manual'])

    if mode == 'archive':
        fred_gaps, pd_stubs = fred_guard_check(pd_merged, dt_start, dt_end)
        if pd_stubs is not None and pd_stubs.shape[0] > 0:
            pd_merged = upsert_calendars(
                pd_merged,
                pd_stubs,
                to_local_timestamp_sec(dt_start),
                to_local_timestamp_sec(dt_end),
                reconcile=False
            )
            logger.warning(f"[{mode}] FRED guard inserted {pd_stubs.shape[0]} placeholder row(s) (time of day unknown, 12:30 UTC)")

    state[mode] = pd_merged
    write_calendar_to_disk(pd_merged, file_name)

    logger.info(f"[{mode}] refresh done in {int(time.time() * 1000) - started_ms:,} ms, rows: {pd_merged.shape[0]}")

def fetch_due_events() -> pd.DataFrame:
    pd_source : Optional[pd.DataFrame] = state['archive'] if state['archive'] is not None else state['current']
    return get_pending_events(pd_source, local_now(), param['poll_window_min'] * 60)

def next_daily_refresh_at(now_local : datetime) -> datetime:
    target : datetime = now_local.replace(hour=param['archive_hour'], minute=param['archive_min'], second=0, microsecond=0)
    if target <= now_local:
        target = target + timedelta(days=1)
    return target

async def poll_pending_events() -> None:
    '''
    Fast poll: every --poll_interval_sec from the scheduled print time until the 'actual' lands
    (bounded by --poll_window_min and --poll_max_attempts), then back to idle until the next day.
    '''
    attempts : int = 0
    while attempts < int(param['poll_max_attempts']):
        due : pd.DataFrame = fetch_due_events()
        if due.shape[0] == 0:
            if attempts > 0:
                logger.info(f"All due events released after {attempts} fast poll(s)")
            return
        if not llm_calls_left():
            logger.warning("LLM daily call cap reached, stop polling")
            return

        attempts += 1
        due_description : str = ', '.join(
            f"{row['region']}:{row['event']}@{row['datetime']}" for _, row in due.iterrows()
        )
        logger.info(f"Fast poll #{attempts}/{param['poll_max_attempts']}: {due.shape[0]} due event(s) -> {due_description}")

        if param['calendar_source'] == 'llm':
            actuals : List[Dict[str, Any]] = fetch_actuals_from_llm(due, local_now())
        elif param['dry_run']:
            # offline fixture: synthesise the print so the patch + reclassify path stays testable
            actuals = [
                {
                    'region' : row['region'],
                    'event' : row['event'],
                    'datetime' : row['datetime'],
                    'actual' : float(row['forecast']) if pd.notna(row['forecast']) else 1.0
                }
                for _, row in due.iterrows()
            ]
        else:
            poll_regions : List[str] = []
            for region in list(param['archive_regions']) + list(param['regions']):
                normalized = normalize_region(region)
                if normalized not in poll_regions:
                    poll_regions.append(normalized)
            actuals = fetch_actuals_tradingview(poll_regions)
        if actuals:
            for mode in ['archive', 'current']:
                if state[mode] is None:
                    continue
                patched, updated, patched_rows = apply_actuals(state[mode], actuals)
                if updated > 0:
                    state[mode] = patched
                    write_calendar_to_disk(patched, export_file_name(mode))
                    notify_economic_prints(patched_rows)

        await asyncio.sleep(int(param['poll_interval_sec']))

    logger.warning(f"Gave up polling after {param['poll_max_attempts']} attempts, will retry on the next scan")

def seconds_until_next_wakeup() -> int:
    '''Idle tick, shortened so we wake exactly when the next pending print is scheduled.'''
    wake_sec : int = int(param['idle_scan_interval_sec'])
    pd_source : Optional[pd.DataFrame] = state['archive'] if state['archive'] is not None else state['current']
    if pd_source is not None and pd_source.shape[0] > 0:
        ts_sec = pd.to_numeric(pd_source['calendar_item_timestamp_sec'], errors='coerce')
        actual_missing = pd.isna(pd.to_numeric(pd_source['actual'], errors='coerce'))
        now_sec : int = to_local_timestamp_sec(local_now())
        future_ts = ts_sec[actual_missing & (ts_sec > now_sec)]
        if future_ts.shape[0] > 0:
            wake_sec = min(wake_sec, max(1, int(future_ts.min()) - now_sec))
    return max(1, wake_sec)

async def main() -> None:
    parse_args()

    if not param['dry_run']:
        resolve_credentials()

    state['manual'] = load_manual_events(full_path(param['manul_event_file_name']))
    # Preload history from disk so a restart keeps the archive before the first refresh.
    state['current'] = load_calendar_from_disk(full_path(param['export_csv_file_name']))
    state['archive'] = load_calendar_from_disk(full_path(param['archive_export_csv_file_name']))

    try:
        redis_client : Optional[StrictRedis] = init_redis_client()
    except Exception as redis_err:
        redis_client = None
        logger.info(f"Failed to connect to redis. Still run but not publishing to it. {redis_err}")

    next_refresh : datetime = local_now() # refresh immediately on startup
    loop_counter : int = 0
    notification_params : Dict[str, Any] = param['notification']

    while True:
        try:
            now_local : datetime = local_now()

            if now_local >= next_refresh:
                refresh_calendar('archive')
                refresh_calendar('current')
                next_refresh = next_daily_refresh_at(local_now())
                logger.info(f"Next daily refresh at {next_refresh.strftime('%Y-%m-%d %H:%M')}")

            await poll_pending_events()

            if redis_client:
                publish_calendars_to_redis(redis_client)

            usage : Dict[str, Any] = param['usage']
            logger.info(
                f"[loop# {loop_counter}] day={usage['day']} llm calls={usage['calls']:,} "
                f"in_tokens={usage['input_tokens']:,} out_tokens={usage['output_tokens']:,} "
                f"est_cost=${estimate_cost_usd():.4f}"
            )

            if param['run_once']:
                logger.info("--run_once Y, exiting")
                return

            sleep_sec : int = seconds_until_next_wakeup()
            await asyncio.sleep(sleep_sec)

        except Exception as loop_err:
            err_msg = f'loop error {loop_err} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}'
            logger.error(err_msg)
            dispatch_notification(title=f"{param['current_filename']} {param['instance_name']} error.", message=err_msg, footer=param['notification']['footer'], params=notification_params, log_level=LogLevel.ERROR, logger=logger)
            await asyncio.sleep(int(param['idle_scan_interval_sec']))

        finally:
            loop_counter += 1

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    except Exception as e:
        logger.info(f"Unexpected error: {e}")


