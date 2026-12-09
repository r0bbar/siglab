import sys
import traceback
from typing import List, Dict, Any, Union
import json
from  datetime import datetime
import time
import uuid
import logging
from pprint import pformat
from redis import StrictRedis

from siglab_py.exchanges.any_exchange import AnyExchange
from siglab_py.constants import JSON_SERIALIZABLE_TYPES

logger = logging.getLogger()

'''
Example,
    spot        'BTC/USDT'
    perpetual   'BTC/USDT:USDT'
In both cases, BTC is base ccy, and USDT is quote ccy.

crypto/CCXT convention is, 
    For spot, in base ccy. 
    For perpetual contracts, this is in # contracts, not base ccy.
Here, Order.amount is always in base ccy regardless whether you're trading spot or perpetual. 

leg_room_bps: 
    For limit orders, when order is executed, limit price be ...
        buy order: best ask * (1 + leg_room_bps/10000) 
        sell order: best bid * (1 - leg_room_bps/10000)
    Thus a positive leg room means you're more aggressive to trying to get the order filled: Buy at higher price, Sell at lower price. 
'''
class Order:
    def __init__(
        self,
        ticker : str,
        side : str,  # buy/sell
        amount : float,
        order_type : str, # market/limit
        leg_room_bps : float = 0,
        time_in_force : str = None, # gft, day, ioc, fok. atm only [gft] supported
        reduce_only : bool = False,
        fees_ccy : Union[str, None] = None,
        non_unified_params : Dict[str, Union[str, float, bool]] = {},
        uid : str = None
    ) -> None:
        if amount<=0:
            raise ValueError(f"amount must be >0!")
            
        self.ticker = ticker
        self.side = side.strip().lower()
        self.amount = amount
        self.order_type = order_type.strip().lower()
        self.leg_room_bps = leg_room_bps
        self.time_in_force = time_in_force.strip().lower() if time_in_force else None
        self.reduce_only = reduce_only
        self.fees_ccy = fees_ccy
        self.non_unified_params = non_unified_params

        self.dispatched_amount : float = 0 # This is amount in base ccy, with rounding + multiplier applied (So for contracts with multiplier!=1, this is no longer amount in base ccy.)
        self.dispatched_price : Union[None, float] = None

        self.timestamp_ms = int(datetime.now().timestamp() * 1000)

        self.uid = str(uuid.uuid4()) if not uid else uid

    def to_dict(self) -> Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES]:
        return {
            "ticker" : self.ticker,
            "side" : self.side,
            "amount" : self.amount,
            "order_type" : self.order_type,
            "leg_room_bps" : self.leg_room_bps,
            "time_in_force" : self.time_in_force,
            "reduce_only" : self.reduce_only,
            "fees_ccy" : self.fees_ccy,
            "dispatched_amount" : self.dispatched_amount,
            "dispatched_price" : self.dispatched_price,
            "timestamp_ms" : self.timestamp_ms,
            "non_unified_params" : self.non_unified_params,
            "uid" : self.uid
        }

'''
For limit orders, if not filled within wait_fill_threshold_ms, we'd try cancel and resend un-filled amount as market order.
wait_fill_threshold_ms default to -1: Means wait forever until fully filled.

time_in_force: gft, day, ioc, fok. atm only [gft] supported

gft (Good for Time): If market order fail to get filled within 'wait_fill_threshold_ms' (DivisiblePosition's attribute), Limit order will be cancelled. Remaining amount will not be resent as market order. gateway will simply continue on to next slice.

instructions: Default None (i.e. No non default instructions passed to gateway)
    better_than_ref: only dispatch order to exchange if best better than ref_price. For example, long only if best_ask lower than ref_price the moment when the slice about to get sent off.
'''
class DivisiblePosition(Order):
    def __init__(
        self,
        ticker : str,
        side : str,  # buy/sell
        amount : float,
        order_type : str, # market/limit
        leg_room_bps : float,
        time_in_force : str = None, # gft, day, ioc, fok. atm only [gft] supported
        reduce_only : bool = False,
        fees_ccy : Union[str, None] = None,
        slices : int = 1,
        wait_fill_threshold_ms : float = -1,
        ref_price : float = None,
        instructions : List[str] = None, # List of execution instructions.
        max_slippage_from_ref_price_bps : int = None, 
        non_unified_params : Dict[str, Union[str, float, bool]] = {},
        expected_pos_after_execution : float = None,
        uid : str = None
    ) -> None:
        if amount<=0:
            raise ValueError(f"amount must be >0!")

        super().__init__(
            ticker=ticker, 
            side=side, 
            amount=amount, 
            order_type=order_type, 
            leg_room_bps=leg_room_bps, 
            time_in_force=time_in_force,
            reduce_only=reduce_only, 
            fees_ccy=fees_ccy, 
            non_unified_params=non_unified_params,
            uid=uid
        )

        self.slices = slices
        self.wait_fill_threshold_ms = wait_fill_threshold_ms
        self.ref_price = ref_price
        self.instructions = instructions
        self.max_slippage_from_ref_price_bps = max_slippage_from_ref_price_bps
        self.multiplier = 1
        self.filled_amount : Union[float, None] = None
        self.average_cost : Union[float, None] = None
        self.fees : Union[float, None] = None
        self.pos : Union[float, None] = None # in base ccy, after execution. (Not in USDT or quote ccy, Not in # contracts)

        '''
        This is for post-trade position check, in case if fetch_order(order_id) failed.
        'expected_pos_after_execution': specify initial position in base ccy (not # contracts), before this trade is executed. 
        If 'expected_pos_after_execution' is None:
            ENTRY: reduce_only = false --> Assuming single slice entries starting flat, after trade pos should be same as 'amount' if 'expected_pos_after_execution' is None
            EXIT: reduce_only = true --> Assuming single slice exits, after trade pos should be zero
        '''
        self.expected_pos_after_execution = expected_pos_after_execution if expected_pos_after_execution else (amount if not reduce_only else 0)

        self.done : bool = False
        self.execution_err : str = ""

        self.dispatched_slices : List[Order] = []
        self.executions : Dict[str, Dict[str, Any]] = {}

        self.timestamp_ms = int(datetime.now().timestamp() * 1000)
        self.done_timestamp_ms = None

    def to_slices(self) -> List[Order]:
        slices : List[Order] = []

        remaining_amount_in_base_ccy : float = self.amount
        slice_amount_in_base_ccy : float = self.amount / self.slices
        for i in range(self.slices):
            if remaining_amount_in_base_ccy>0:
                if remaining_amount_in_base_ccy >= slice_amount_in_base_ccy:
                    slice = Order(
                        ticker=self.ticker, 
                        side=self.side, 
                        amount=slice_amount_in_base_ccy, 
                        leg_room_bps=self.leg_room_bps, 
                        time_in_force=self.time_in_force,
                        reduce_only=self.reduce_only,
                        fees_ccy=self.fees_ccy,
                        order_type=self.order_type,
                        non_unified_params=self.non_unified_params
                        )
                    
                else:
                    # Last slice
                    slice = Order(
                        ticker=self.ticker, 
                        side=self.side, 
                        amount=remaining_amount_in_base_ccy, 
                        leg_room_bps=self.leg_room_bps, 
                        time_in_force=self.time_in_force,
                        reduce_only=self.reduce_only,
                        fees_ccy=self.fees_ccy,
                        order_type=self.order_type,
                        non_unified_params=self.non_unified_params
                    )

                slices.append(slice)
                    
        return slices

    def append_execution(
        self,
        order_id : str,
        execution : Dict[str, Any]
    ):
        self.executions[order_id] = execution

    def get_execution(
        self,
        order_id : str
    ) -> Dict[str, Any]:
        return self.executions[order_id]

    def get_executions(self) -> Dict[str, Dict[str, Any]]:
        return self.executions

    '''
    The purpose of patch_executions is to fix erroneous exchange response where filled, amount or average None when status already 'closed'.

    Example hyperliquid don't have 'average' in response JSON:
        {
            'info': {
                'order': {
                    'coin': 'SUSHI', 
                    'side': 'B', 
                    'limitPx': '0.79252', 
                    'sz': '0.0', 
                    'oid': xxx, 
                    'timestamp': xxx, 
                    'origSz': '30.0'
                }, 
                'status': 'filled', 
                'statusTimestamp': xxx}, 
                'id': 'xxx', 
                'clientOrderId': None, 
                'timestamp': xxx, 
                'datetime': 'xxx', 
                'lastTradeTimestamp': None, 
                'lastUpdateTimestamp': xxx, 
                'symbol': 'SUSHI/USDC:USDC', 
                'type': None, 
                'timeInForce': None, 
                'postOnly': None, 
                'reduceOnly': None, 
                'side': 'buy', 
                'price': 0.79252, 
                'triggerPrice': None, 
                'amount': 30.0, 
                'cost': 23.7756, 
                'average': None, <-- No average cost?
                'filled': 30.0, 
                'remaining': 0.0, 
                'status': 'closed', 
                'fee': None, 
                'trades': [], 
                'fees': [], 
                'stopPrice': None, 
                'takeProfitPrice': None, 
                'stopLossPrice': None
            }

        A second example, sometimes even 'amount', 'filled' and 'average' both None, but status is 'filled':
            [
                {
                    'info': {
                        'order': {
                            'coin': 'BTC', 
                            'side': 'A', 
                            'limitPx': '84389.0', 
                            'sz': '0.0',
                            'oid': xxx, 
                            'timestamp': xxx, 
                            'origSz': '0.01184'
                        },
                        'status': 'filled', 
                        'statusTimestamp': xxx
                    }, 
                    'id': 'xxx',
                    'clientOrderId': None, 
                    'timestamp': xxx, 
                    'datetime': 'xxx', 
                    'lastTradeTimestamp': None, 
                    'lastUpdateTimestamp': None, 
                    'symbol': 'BTC/USDC:USDC', 
                    'type': None, 
                    'timeInForce': None,
                    'postOnly': None, 
                    'reduceOnly': None, 
                    'side': 'sell', 
                    'price': 84389.0,
                    'triggerPrice': None, 
                    'amount': None, <-- No amount!?!
                    'cost': None, 
                    'average': None, <-- No average!?!
                    'filled': None,    <-- No filled!?!
                    'remaining': 0.0, 
                    'status': 'closed', 
                    'fee': None, 'trades': [], 'fees':
                    [], 'stopPrice': None, 'takeProfitPrice': None, 'stopLossPrice': None}
                ]
        '''
    def patch_executions(self):
        for order_id in self.executions:
            execution = self.executions[order_id]
            execution['patch'] = {}
            execution['patch']['average'] = None
            execution['patch']['filled'] = 0
            execution['patch']['amount'] = 0

            slice_id = execution['slice_id']
            corresponding_slice = self.dispatched_slices[slice_id]

            status = execution['status']
            if status and status.strip().lower() in [ 'closed', 'canceled' ]:
                if 'average' in execution:
                    if not execution['average']:
                        if 'price' in execution and execution['price']:
                            execution['patch']['average'] = execution['price']
                        else:
                            execution['patch']['average'] = corresponding_slice.dispatched_price
                    else:
                        execution['patch']['average'] = execution['average']

                if 'filled' in execution:
                    if not execution['filled']:
                        execution['patch']['filled'] = corresponding_slice.dispatched_amount
                    else:
                        execution['patch']['filled'] = execution['filled']

                if 'amount' in execution:
                    if not execution['amount']:
                        if 'filled' in execution and execution['filled']:
                            execution['patch']['amount'] = execution['filled']
                        else:
                            execution['patch']['amount'] = corresponding_slice.dispatched_amount
                    else:
                        execution['patch']['amount'] = execution['amount']
        
    def get_filled_amount(self) -> float:
        filled_amount : float = 0

        try:
            # filled_amount is in base ccy
            filled_amount = sum(
                                [ 
                                    (
                                        self.executions[order_id]['filled'] 
                                        if 'filled' in self.executions[order_id] and self.executions[order_id]['filled'] 
                                        else ( # This chunk of code is nasty, however necessary. Sometimes exchanges order closed and [fully] filled. But CCTX set 'filled' to Zero here.
                                            self.executions[order_id]['amount'] 
                                            if (self.executions[order_id]['amount'] and self.executions[order_id]['status'].strip().lower()=='closed')
                                            else (
                                                self.executions[order_id]['patch']['filled'] # Approximate with slice's dispatched_amount
                                                if self.executions[order_id]['status'].strip().lower()=='closed'
                                                else 0
                                            ) 
                                        )
                                    )  * self.multiplier 
                                    for order_id in self.executions 
                                    if self.executions[order_id]['status'].strip().lower() in [ 'closed', 'canceled' ]
                                ]
                            )
            if self.side=='sell':
                filled_amount = -1 * filled_amount

        except Exception as e:
            logger.error(f"get_filled_amount blew up! {e} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}")
            logger.error(f"{pformat(self.executions, indent=2, width=100)}")
            raise e

        return filled_amount

    def get_average_cost(self) -> float:
        average_cost : float = 0

        try:
            total_amount : float = abs(self.get_filled_amount()) # filled_amount is in base ccy, also a negative number of it's a short. So we need take 'abs' value here.
            
            average_cost = sum(
                [ 
                    (
                        self.executions[order_id]['average'] 
                        if 'average' in self.executions[order_id] and self.executions[order_id]['average'] 
                        else (
                            self.executions[order_id]['price'] 
                            if self.executions[order_id]['price'] 
                            else self.executions[order_id]['patch']['average']
                        )
                    ) * 
                    (
                        self.executions[order_id]['filled'] 
                        if 'filled' in self.executions[order_id] and self.executions[order_id]['filled'] 
                        else ( # This chunk of code is nasty, however necessary. Sometimes exchanges order closed and [fully] filled. But CCTX set 'filled' to Zero here.
                            self.executions[order_id]['amount'] 
                            if (self.executions[order_id]['amount'] and self.executions[order_id]['status'].strip().lower()=='closed')
                            else (
                                self.executions[order_id]['patch']['filled'] # Approximate with slice's dispatched_amount
                                if self.executions[order_id]['status'].strip().lower()=='closed'
                                else 0
                            ) 
                        )
                    ) * self.multiplier # get_filled_amount returns filled amount in base ccy, so here you need multiplier correspondingly
                    for order_id in self.executions 
                    if self.executions[order_id]['status'] and self.executions[order_id]['status'].strip().lower() in [ 'closed', 'canceled' ]
                ]
            )
            average_cost = average_cost / total_amount if total_amount!=0 else 0

        except Exception as e:
            logger.error(f"get_average_cost blew up! {e} {str(sys.exc_info()[0])} {str(sys.exc_info()[1])} {traceback.format_exc()}")
            logger.error(f"{pformat(self.executions, indent=2, width=100)}")
            raise e

        return average_cost

    def get_fees(
        self
    ) -> float:
        fees : float = 0
        if self.fees_ccy:
            for order_id in self.executions:
                execution = self.executions[order_id]
                if 'order_trades' in execution and execution['order_trades']:
                    logger.info(f"fees aggregated from private trades")
                    for trade in execution['order_trades']:
                        if trade['fee'] and trade['fee']['cost'] and trade['fee']['currency'].strip().upper()==self.fees_ccy.strip().upper():
                            fees += float(trade['fee']['cost'])
                else:
                    logger.info(f"fees aggregated from orders")
                    if (
                        'fee' in execution
                        and execution['fee'] 
                        and execution['fee']['cost'] 
                        and execution['fee']['currency'].strip().upper()==self.fees_ccy.strip().upper()
                    ):
                        fees += float(execution['fee']['cost'])
        return fees

    def to_dict(self) -> Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES]:
        rv = super().to_dict()
        rv['slices'] = self.slices
        rv['wait_fill_threshold_ms'] = self.wait_fill_threshold_ms
        rv['ref_price'] = self.ref_price
        rv['instructions'] = self.instructions
        rv['max_slippage_from_ref_price_bps'] = self.max_slippage_from_ref_price_bps
        rv['executions'] = self.executions
        rv['filled_amount'] = self.filled_amount
        rv['average_cost'] = self.average_cost
        rv['fees'] = self.fees
        rv['pos'] = self.pos
        rv['done'] = self.done
        rv['execution_err'] = self.execution_err
        rv['timestamp_ms'] = self.timestamp_ms
        rv['done_timestamp_ms'] = self.done_timestamp_ms
        rv['non_unified_params'] = self.non_unified_params
        rv['expected_pos_after_execution'] = self.expected_pos_after_execution
        rv['uid'] = self.uid
        return rv

def execute_positions(
    redis_client : StrictRedis, 
    positions : List[DivisiblePosition], 
    ordergateway_pending_orders_topic : str,
    ordergateway_executions_topic : str
    ) -> Union[Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES], None]:
    executed_positions : Union[Dict[JSON_SERIALIZABLE_TYPES, JSON_SERIALIZABLE_TYPES], None] = None

    dispatched_uids = [ position.uid for position in positions ]
    logger.info(f"dispatched_uids {dispatched_uids}")

    # https://redis.io/commands/publish/
    _positions = [ position.to_dict() for position in positions ]
    redis_client.set(name=ordergateway_pending_orders_topic, value=json.dumps(_positions).encode('utf-8'), ex=60*15)

    # Wait for fills
    fills_received : bool = False
    while not fills_received:
        try:
            keys = redis_client.keys()
            for key in keys:
                s_key : str = key.decode("utf-8")
                if s_key==ordergateway_executions_topic:
                    message = redis_client.get(key)
                    if message:
                        message = message.decode('utf-8')
                        _executed_positions = json.loads(message)
                        executed_positions = []
                        for executed_position in _executed_positions:
                            if executed_position['uid'] in dispatched_uids:
                                executed_positions.append(executed_position)
                                logger.info(f"uid {executed_position['uid']} included")
                            else:
                                logger.info(f"uid {executed_position['uid']} filtered")
                            logger.error(f"{pformat(executed_position, indent=2, width=100)}")

                        if executed_positions:
                            # DO NOT BREAK loop until you've received fills from gateway
                            fills_received = True
                            redis_client.delete(key)
                            break

        except Exception as loop_err:
            raise loop_err
        finally:
            time.sleep(1)

    return executed_positions
