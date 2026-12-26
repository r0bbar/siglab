r'''
economic_util.py - ONE home for "what does an economic print MEAN for a risk asset like BTC".

Moved out of market_data_providers/economic_calendar_provider.py (2026-12-26) so BOTH the live feed
and a backtest / strategy_executor read the same quadrant instead of each carrying its own copy:
    economic_calendar_provider.py  ->  EVENT_POSNEG_MAP, classify_ecovents_metric, parse_metric_number
    backtests/whip_fade_15m_crypto.py -> direction of a surprise print (it used to carry its own
                                        SMALLER_BETTER_EVENT_CODES list, now it calls this module)
The provider imports only the three names it calls (EVENT_POSNEG_MAP, classify_ecovents_metric,
parse_metric_number); anything else belongs here, import it straight from this module.

pos_neg IS A QUADRANT, NOT A CONSTANT OF event_code
---------------------------------------------------
event_code is static; what a print means depends on DID IT SURPRISE (actual != forecast), so every
map value is a lambda (actual, previous, forecast, risk_regime = None, inflation_last = None) -> str.

    axis 1  SURPRISE vs IN-LINE  (from the print: actual vs forecast)
            in-line  (actual == forecast) -> 'neutral'. The print carries NO directional
                     information; a strategy that must be directional there takes the direction from
                     the PRICE regime (24 x 1h EMA / the session open), never from the calendar.
                     Measured 2026-12-25/26 (SOL 15m, 2024-03..2026-12, 55 in-line prints):
                     in-line prints are NOT quieter than surprises - median excursion from the
                     print-bar open = 3.07 pre-print-ATR vs 2.10 on a surprise - and the 24x1h EMA
                     regime direction is a coin flip there (hit 2h 46-55% per event, 42/50/55% by
                     year 2024/2025/2026).
            surprise (actual != forecast) -> the miss + the event polarity decide (EVENT_POSNEG_MAP).
    axis 2  EVENT POLARITY       SMALLER_BETTER (inflation / rates: a hot print is 'bearish') or
                                 BIGGER_BETTER (activity / surveys: a beat is 'bullish').
    axis 3  POLICY + TAPE        only for the US LABOUR prints (non_farm_payrolls, unemployment_rate):
                                 the sign of a jobs surprise also depends on whether core inflation
                                 is above the Fed's target (inflation_last) and on the tape
                                 (risk_regime). See LABOUR_SURPRISE_POSNEG.
'''
import re
import enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

EconomicCalendarEventPosNeg : enum = enum.Enum('PosNeg', 'UNDEFINED SMALLER_BETTER BIGGER_BETTER')

# (actual, previous, forecast, risk_regime=None, inflation_last=None) -> pos_neg.
#   risk_regime    = the WALLSTREET axis ('bull' | 'bear' | None). None = unknown.
#   inflation_last = the POLICY axis: the last released core inflation prints (Dict
#                    {event_code : last_actual}, or a scalar / sequence of floats).
# Only the two US labour lambdas read those two; every other event ignores them.
PosNegQuadrant = Callable[..., str]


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


def posneg_quadrant(
        event_pos_neg : EconomicCalendarEventPosNeg,
        inline_pos_neg : str = 'neutral',
        event_code : str = ''
    ) -> PosNegQuadrant:
    '''
    Resolver for a LEGACY static map value (SMALLER_BETTER / BIGGER_BETTER enum): the 2-cell
    quadrant of that polarity.  EVENT_POSNEG_MAP carries explicit lambdas; this is what
    classify_ecovents_metric falls back to when a caller passes an old style map.
    risk_regime / inflation_last are accepted for contract parity and ignored.
    '''
    def _classify(actual : float, previous : float, forecast : float,
                  risk_regime : Optional[str] = None, inflation_last : Any = None) -> str:
        if actual == forecast:
            return inline_pos_neg
        hotter : bool = actual > forecast
        better : bool = (not hotter) if event_pos_neg == EconomicCalendarEventPosNeg.SMALLER_BETTER else hotter
        return 'bullish' if better else 'bearish'
    _classify.__name__ = f"posneg_{event_code or event_pos_neg.name.lower()}"
    return _classify


r'''
US LABOUR PRINTS (non_farm_payrolls / unemployment_rate) - the 3-axis quadrant.

The sign of a jobs surprise is NOT a property of the event_code alone, so the lambda takes both
non-calendar axes as ARGUMENTS (it cannot invent them from the print):

    axis 1  WALLSTREET   risk_regime argument: 'bull' = the risk asset is ABOVE its trend
                         (24x1h EMA / the session open), 'bear' = below, None = unknown
    axis 2  MAINSTREET   = the print itself. NFP / unemployment IS the mainstreet read, so it is NOT
                           a third independent axis - 'better' = more jobs / fewer unemployed.
    axis 3  POLICY       inflation_last argument = the LAST core inflation prints (core CPI YoY and
                         core PCE YoY), meaned and compared to FED_INFLATION_TARGET_PCT by
                         inflation_above_target(). It is the macro context the print lands in:
                         ABOVE target -> hawkish bias -> the FED PATH prices the print
                                         -> 'bad news is good news'
                         BELOW target -> the Fed has room -> plain 'good news is good news'
                                         (better print 'bullish', worse print 'bearish'), any tape

    inflation  wallstreet  print   market argument                              pos_neg
    ---------  ----------  -----   -------------------------------------------  -------
    above      bull        better  boom tape + good jobs: 'hawkish stays'      bearish
    above      bull        worse   boom tape + bad jobs : 'Fed will ease'      bullish
    above      bear        better  bad tape  + good jobs: lagging data, dump   bearish
    above      bear        worse   bad tape  + bad jobs : recession vs easing  neutral
    above      None        better  (no price regime known)                      bearish
    above      None        worse   (no price regime known)                      bullish
    below      any         better  growth is what is priced, no Fed-path tax   bullish
    below      any         worse   slowdown, no easing rescue priced in         bearish

    Unknowns fall back to the pre-quadrant polarity: inflation_last=None -> read as ABOVE target (the
    2026 regime, and what the provider writes to the csv as it has no macro context) and
    risk_regime=None -> better 'bearish' / worse 'bullish'. The wallstreet axis only ever AGREES with
    that default in 3 of the 4 above-target cells - it turns the 4th (bear + worse) into 'neutral',
    i.e. hand the direction back to the price regime rather than to the calendar.

    MEASURED 2026-12-26 (SOL 15m, 33 NFP surprises with candles, above-target regime only,
    raw 2h move from the print-bar open, wallstreet = 24x1h EMA at the pre-print hour):
                       wallstreet bull        wallstreet bear
        NFP better     n=7   -55 bps         n=10  +22 bps
        NFP worse      n=11  -85 bps         n=5   +84 bps
    i.e. the print does NOT pick the side at all - BOTH cells are negative in a bull tape and BOTH
    positive in a bear tape. What the data shows at NFP is pre-print-tape MEAN REVERSION, not a
    print-driven quadrant (the one cell the quadrant gets right is bull + better = bearish). n=5..11
    per cell is not enough to settle it, and the below-target row cannot be tested at all on a
    2024-2026 sample (core inflation never printed under 2%).
'''
US_LABOUR_EVENT_CODES : List[str] = [ 'non_farm_payrolls', 'unemployment_rate' ]

FED_INFLATION_TARGET_PCT : float = 2.0
# The inflation reads that decide the POLICY axis: the CORE YoY prints, the only scale comparable to
# the 2% target (a 0.3% MoM is not 'below target').
INFLATION_TARGET_EVENT_CODES : List[str] = [ 'core_inflation_rate_yoy', 'core_pce_price_index_yoy' ]


def inflation_above_target(inflation_last : Any) -> Optional[bool]:
    '''
    POLICY axis of the US labour quadrant. inflation_last carries the LAST released core inflation
    prints: a Dict {event_code : last_actual} (only INFLATION_TARGET_EVENT_CODES are read), or a
    scalar / sequence of floats (then every value is read). Returns True when the MEAN of the
    available YoY prints is above FED_INFLATION_TARGET_PCT, False when at or below it, and None when
    nothing usable was passed (the caller has no macro context).
    '''
    values : List[float] = []
    if isinstance(inflation_last, dict):
        for code, value in inflation_last.items():
            if code in INFLATION_TARGET_EVENT_CODES:
                parsed = parse_metric_number(value)
                if parsed is not None:
                    values.append(parsed)
    elif isinstance(inflation_last, (list, tuple, set)):
        for value in inflation_last:
            parsed = parse_metric_number(value)
            if parsed is not None:
                values.append(parsed)
    else:
        parsed = parse_metric_number(inflation_last)
        if parsed is not None:
            values.append(parsed)
    if not values:
        return None
    return (sum(values) / len(values)) > FED_INFLATION_TARGET_PCT


LABOUR_SURPRISE_POSNEG : Dict[Tuple[bool, Optional[str], bool], str] = {
    # (inflation_above_target, risk_regime, mainstreet_better) -> pos_neg
    (True, 'bull', True)  : 'bearish',
    (True, 'bull', False) : 'bullish',
    (True, 'bear', True)  : 'bearish',
    (True, 'bear', False) : 'neutral',
    (True, None,   True)  : 'bearish',
    (True, None,   False) : 'bullish',
    # inflation at / below target: no Fed-path channel left -> good news is good news, whatever the tape
    (False, 'bull', True)  : 'bullish',
    (False, 'bull', False) : 'bearish',
    (False, 'bear', True)  : 'bullish',
    (False, 'bear', False) : 'bearish',
    (False, None,   True)  : 'bullish',
    (False, None,   False) : 'bearish',
}


def labour_surprise_posneg(
        event_code : str,
        actual : float,
        forecast : float,
        risk_regime : Optional[str] = None,
        inflation_last : Any = None
    ) -> str:
    '''
    NFP / unemployment_rate surprise: pos_neg = the LABOUR_SURPRISE_POSNEG quadrant keyed by
    (inflation_above_target, risk_regime, is the mainstreet print better than forecast?).
    Lookup only - it is called by the two labour lambdas of EVENT_POSNEG_MAP, which own the in-line
    short circuit (an in-line print has no surprise to look up).
    inflation_last = the last core inflation prints, see inflation_above_target. None (no macro
    context, which is what the provider writes to the csv) is read as ABOVE target, so the polarity
    stays the pre-quadrant one: better print -> 'bearish', worse print -> 'bullish'.
    '''
    above_target = inflation_above_target(inflation_last)
    if above_target is None:
        above_target = True
    mainstreet_better : bool = (actual > forecast) if event_code == 'non_farm_payrolls' else (actual < forecast)
    return LABOUR_SURPRISE_POSNEG.get((above_target, risk_regime, mainstreet_better), 'neutral')


r'''
EVENT_POSNEG_MAP - one explicit lambda per event_code: (actual, previous, forecast, risk_regime, inflation_last) -> pos_neg.
Every entry is the SAME 2-axis quadrant, spelled out so the cells can be read at a glance:
    IN-LINE (actual == forecast) -> 'neutral'   (no directional information: use the price regime)
    SMALLER_BETTER : actual > forecast (hot)  -> 'bearish' | actual < forecast (cool, 'better') -> 'bullish'
    BIGGER_BETTER  : actual > forecast (beat) -> 'bullish' | actual < forecast (miss, 'worse')  -> 'bearish'
'measured' = SOL 15m, US prints 2024-03..2026-12, hit = share of surprises whose 1h / 2h move went
in the direction above, mean = average signed 2h move in bps (see the header table for the whole list).
'''
EVENT_POSNEG_MAP : Dict[str, Any] = {
    # ---------------- INFLATION / RATES : SMALLER_BETTER (hot print = hawkish = bearish) ----------------
    # core CPI YoY  | quadrant: hot bearish / cool bullish / in-line neutral | measured n=18: 72% 1h, 67% 2h, +113 bps -> HOLDS
    'core_inflation_rate_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # core CPI MoM  | quadrant: hot bearish / cool bullish / in-line neutral | measured n=1 (co-scheduled with YoY, CPI YoY wins the timestamp)
    'core_inflation_rate_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # headline CPI YoY | quadrant: hot bearish / cool bullish / in-line neutral | measured n=0 (TradingView-era code, archive has no print)
    'inflation_rate_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # headline CPI MoM | quadrant: hot bearish / cool bullish / in-line neutral | measured n=0
    'inflation_rate_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # PPI MoM       | quadrant: hot bearish / cool bullish / in-line neutral | measured n=31: 81% 1h, 68% 2h, +46 bps -> HOLDS
    'producer_price_index_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # core PCE MoM  | quadrant: hot bearish / cool bullish / in-line neutral | measured n=11: 73% 1h, 55% 2h, +50 bps -> HOLDS
    'core_pce_price_index_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # core PCE YoY  | quadrant: hot bearish / cool bullish / in-line neutral | measured n=0 (published with the MoM print, MoM wins the timestamp)
    'core_pce_price_index_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # FOMC rate     | quadrant: hike(>forecast) bearish / cut(<forecast) bullish / in-line neutral | measured n=1 surprise (+24 bps), 12 in-line prints are the FOMC events
    'fed_interest_rate_decision' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual < forecast else 'bearish')),
    # ---------------- US LABOUR : the 3-AXIS quadrant (policy x wallstreet x print) ----------------
    # NFP           | quadrant: see LABOUR_SURPRISE_POSNEG (inflation above target: better bearish / worse bullish; below: better bullish / worse bearish). measured n=33: 55% 1h, 48% 2h, +11 bps -> NO edge
    'non_farm_payrolls' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast
        else labour_surprise_posneg('non_farm_payrolls', actual, forecast, risk_regime, inflation_last)),
    # unemployment  | quadrant: same 3-axis table, mainstreet_better = actual < forecast | measured n=15 (co-scheduled with NFP, NFP wins the timestamp)
    'unemployment_rate' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast
        else labour_surprise_posneg('unemployment_rate', actual, forecast, risk_regime, inflation_last)),
    # ---------------- ACTIVITY / SURVEYS : BIGGER_BETTER (a beat is 'bullish', a miss is 'bearish') ----------------
    # JOLTS         | quadrant: beat bullish / miss bearish / in-line neutral | measured n=27: 41% 1h, 41% 2h, -3 bps -> INVERTED, no edge
    'jolts_job_openings' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # ISM mfg PMI   | quadrant: beat bullish / miss bearish / in-line neutral | measured n=33: 52% 1h, 55% 2h, +56 bps -> weak, sign right
    'ism_manufacturing_pmi' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # ISM svc PMI   | quadrant: beat bullish / miss bearish / in-line neutral | measured n=29: 52% 1h, 55% 2h, +44 bps -> weak, sign right
    'ism_services_pmi' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # GDP final     | quadrant: beat bullish / miss bearish / in-line neutral | measured n=4: 50% 1h, 25% 2h, -108 bps -> n too small
    'gdp_growth_rate_qoq_final' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # GDP QoQ (any) | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0 (legacy code; the archive carries _adv/_est/_final)
    'gdp_growth_rate_qoq' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # GDP YoY       | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'gdp_growth_rate_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # GDP adv       | quadrant: beat bullish / miss bearish / in-line neutral | measured n=5: 80% 1h, 60% 2h, +58 bps
    'gdp_growth_rate_qoq_adv' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # GDP 1st-4th est | quadrant: beat bullish / miss bearish / in-line neutral | measured n=3: 33% 1h, 33% 2h, -64 bps
    'gdp_growth_rate_qoq_est' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # building permits | quadrant: beat bullish / miss bearish / in-line neutral | measured n=27: 52% 1h, 56% 2h, +37 bps -> weak, sign right
    'building_permits_prel' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # housing starts | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'housing_starts' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # retail sales MoM | quadrant: beat bullish / miss bearish / in-line neutral | measured n=22: 55% 1h, 50% 2h, -19 bps -> INVERTED, noise
    'retail_sales_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # retail sales YoY | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'retail_sales_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # personal spending | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'personal_spending_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # personal income | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'personal_income_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # durable goods | quadrant: beat bullish / miss bearish / in-line neutral | measured n=28: 54% 1h, 46% 2h, +12 bps -> no edge
    'durable_goods_orders_mom' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # existing home sales | quadrant: beat bullish / miss bearish / in-line neutral | measured n=25: 56% 1h, 52% 2h, -26 bps -> INVERTED, noise
    'existing_home_sales' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # Michigan sentiment | quadrant: beat bullish / miss bearish / in-line neutral | measured n=31: 58% 1h, 58% 2h, +37 bps -> weak, sign right
    'michigan_consumer_sentiment_prel' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # balance of trade | quadrant: beat (wider surplus / narrower deficit) bullish / miss bearish | measured n=0
    'balance_of_trade' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # exports YoY   | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'exports_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # industrial production YoY | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'industrial_production_yoy' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # China NBS PMI | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0 (region china, outside the US study)
    'nbs_manufacturing_pmi' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish')),
    # China RatingDog/Caixin PMI | quadrant: beat bullish / miss bearish / in-line neutral | measured n=0
    'ratingdog_manufacturing_pmi' : lambda actual, previous, forecast, risk_regime = None, inflation_last = None : (
        'neutral' if actual == forecast else ('bullish' if actual > forecast else 'bearish'))
}


def classify_ecovents_metric(
                                actual : Any,
                                previous : Any,
                                forecast : Any,
                                event_code : Optional[str],
                                event_posneg_map : Dict[str, Any],
                                risk_regime : Optional[str] = None,
                                inflation_last : Optional[Dict[str, float]] = None
    ) -> str:
    '''
    Deviations, both intentional:
      - None / NaN inputs short circuit to '' (the OKX version would classify a NaN
        'actual' as 'bearish' for a mapped event_code).
      - a 0 value short circuits to ''. Same outcome the OKX version had, because
        `if actual and forecast and previous` is falsy for 0.
      - pos_neg is a QUADRANT of (event_code, did the print surprise?): the map value is a
        PosNegQuadrant lambda (actual, previous, forecast, risk_regime, inflation_last) -> pos_neg.
        A legacy static map value (SMALLER_BETTER / BIGGER_BETTER) is still understood and resolves
        to the default quadrant of that polarity.
      - risk_regime is the WALLSTREET axis ('bull' | 'bear' | None) and inflation_last is the POLICY
        axis (the last core inflation prints, e.g. {'core_inflation_rate_yoy' : 2.9,
        'core_pce_price_index_yoy' : 2.8}). Both are only read by the US labour quadrant
        (LABOUR_SURPRISE_POSNEG). None = unknown = the price/macro-independent default, which is all
        the provider can know (it has no candles and no macro context).
    '''
    actual = parse_metric_number(actual)
    previous = parse_metric_number(previous)
    forecast = parse_metric_number(forecast)

    if not actual or not forecast or not previous or not event_code or event_code not in event_posneg_map:
        return ""

    event_pos_neg = event_posneg_map[event_code]
    if not callable(event_pos_neg):
        if not isinstance(event_pos_neg, EconomicCalendarEventPosNeg):
            return ""
        event_pos_neg = posneg_quadrant(event_pos_neg, event_code=str(event_code))

    try:
        pos_neg = event_pos_neg(actual, previous, forecast, risk_regime, inflation_last)
    except TypeError:
        try:
            # a quadrant lambda without the inflation axis (4 arguments) still works
            pos_neg = event_pos_neg(actual, previous, forecast, risk_regime)
        except TypeError:
            # a caller-supplied legacy 3-argument lambda still works
            pos_neg = event_pos_neg(actual, previous, forecast)

    return str(pos_neg or "")


def econ_print_pos_neg(
        event_code : Optional[str],
        actual : Any,
        forecast : Any,
        previous : Any = None,
        risk_regime : Optional[str] = None,
        inflation_last : Any = None,
        event_posneg_map : Optional[Dict[str, Any]] = None
    ) -> str:
    '''
    ONE-CALL resolver for callers that already hold a concrete print: looks event_code up in
    EVENT_POSNEG_MAP and runs its quadrant lambda. It calls the lambda DIRECTLY, i.e. it does NOT go
    through classify_ecovents_metric's legacy `if not actual or not forecast or not previous` guard,
    which blanks a genuine 0 print (0.0% PPI MoM / 0.0 durable goods MoM do exist in the archive:
    8 of 330 mapped US prints) and needs a 'previous' the lambdas never read. Only a missing
    actual / forecast (None, NaN, 'N/A', ...) returns ''.
    Returns 'bullish' | 'bearish' | 'neutral' | '' (unknown event_code or unusable numbers).
    '''
    pos_neg_map = EVENT_POSNEG_MAP if event_posneg_map is None else event_posneg_map
    if event_code not in pos_neg_map:
        return ''
    quadrant = pos_neg_map[event_code]
    if not callable(quadrant):
        if not isinstance(quadrant, EconomicCalendarEventPosNeg):
            return ''
        quadrant = posneg_quadrant(quadrant, event_code=str(event_code))
    a = parse_metric_number(actual)
    f = parse_metric_number(forecast)
    if a is None or f is None:
        return ''
    p = parse_metric_number(previous)
    if p is None:
        p = a
    try:
        pos_neg = quadrant(a, p, f, risk_regime, inflation_last)
    except TypeError:
        try:
            pos_neg = quadrant(a, p, f, risk_regime)
        except TypeError:
            pos_neg = quadrant(a, p, f)
    return str(pos_neg or '')


def econ_print_direction(
        event_code : Optional[str],
        actual : Any,
        forecast : Any,
        previous : Any = None,
        risk_regime : Optional[str] = None,
        inflation_last : Any = None,
        event_posneg_map : Optional[Dict[str, Any]] = None
    ) -> int:
    '''+1 long / -1 short / 0 = no calendar direction, straight from econ_print_pos_neg.'''
    pos_neg = econ_print_pos_neg(event_code, actual, forecast, previous, risk_regime, inflation_last, event_posneg_map)
    if pos_neg == 'bullish':
        return 1
    if pos_neg == 'bearish':
        return -1
    return 0


def risk_regime_from_close_vs_ema(close : Any, ema_long : Any) -> Optional[str]:
    '''
    WALLSTREET axis from a price regime proxy: 'bull' when the hi (1h) close sits ABOVE its long EMA
    (the 24 x 1h EMA the whip study used), 'bear' when below, None when either value is missing or
    they are equal.
    '''
    c = parse_metric_number(close)
    e = parse_metric_number(ema_long)
    if c is None or e is None or c == e:
        return None
    return 'bull' if c > e else 'bear'


def last_inflation_prints(
        pd_economic_calendars : Any,
        as_of_ms : int,
        event_codes : Optional[List[str]] = None,
        lookback_days : int = 400
    ) -> Dict[str, float]:
    '''
    POLICY axis input for a print at as_of_ms: the LAST RELEASED actual of each core inflation print
    strictly BEFORE as_of_ms (default: core CPI YoY + core PCE YoY). Returns {event_code : value};
    an event with no earlier release, or an unparseable 'actual', is simply absent. NO look-ahead:
    only rows whose calendar_item_timestamp_ms < as_of_ms are read.
    '''
    codes = INFLATION_TARGET_EVENT_CODES if event_codes is None else list(event_codes)
    try:
        if pd_economic_calendars is None or pd_economic_calendars.shape[0] == 0:
            return {}
        if not {'event_code', 'calendar_item_timestamp_ms', 'actual'}.issubset(set(pd_economic_calendars.columns)):
            return {}
    except Exception:
        return {}
    lookback_ms : int = int(lookback_days) * 86_400_000
    sel = pd_economic_calendars[
        (pd_economic_calendars['event_code'].isin(codes))
        & (pd_economic_calendars['calendar_item_timestamp_ms'] < as_of_ms)
        & (pd_economic_calendars['calendar_item_timestamp_ms'] >= as_of_ms - lookback_ms)
    ]
    out : Dict[str, float] = {}
    if sel.shape[0] == 0:
        return out
    for code, grp in sel.groupby('event_code'):
        for value in grp.sort_values('calendar_item_timestamp_ms')['actual'].tolist()[::-1]:
            parsed = parse_metric_number(value)
            if parsed is not None:
                out[str(code)] = parsed
                break
    return out

