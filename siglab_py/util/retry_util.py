import asyncio
import inspect
import time
from functools import wraps

def retry(
        num_attempts : int = 1,
        pause_between_retries_ms : int = 1000,
        logger = None
        ):
    '''
    Retry a function on exception.

    Sync functions: attempts are separated by a blocking time.sleep(pause_between_retries_ms).
        On exhaustion, raise Exception(err_msg) from the last error.

    Async (coroutine) functions: attempts are separated by an awaited asyncio.sleep(pause_between_retries_ms),
        so the event loop is NEVER blocked. On exhaustion, the ORIGINAL exception is re-raised (not wrapped),
        so callers can still catch specific exceptions, e.g. ccxt's OrderNotFound.
    '''
    def decorator(method):
        if inspect.iscoroutinefunction(method):
            @wraps(method)
            async def async_wrapper(*args, **kw):
                for i in range(num_attempts):
                    try:
                        result = await method(*args, **kw)
                        if i>0:
                            print(f"retry_util.retry done {method.__name__} on #{i+1} call. {args} {kw}")
                        return result
                    except Exception as retry_error:
                        if i==(num_attempts-1):
                            err_msg = f"retry_util.retry gave up {method.__name__} after {num_attempts} calls. {args} {kw}. {retry_error}"
                            if logger:
                                logger.error(err_msg)
                            else:
                                print(err_msg)
                            raise

                        print(f"retry_util.retry failed {method.__name__} on #{i+1} call, retrying. {retry_error}")

                    await asyncio.sleep(pause_between_retries_ms/1000)

            return async_wrapper

        @wraps(method)
        def wrapper(*args, **kw):
            for i in range(num_attempts):
                try:
                    result = method(*args, **kw)
                    if i>0:
                        print(f"retry_util.retry done {method.__name__} on #{i+1} call. {args} {kw}")
                    return result
                except Exception as retry_error:
                    if i==(num_attempts-1):
                        err_msg = f"retry_util.retry gave up {method.__name__} after {num_attempts} calls. {args} {kw}. {retry_error}"
                        if logger:
                            logger.error(err_msg)
                        else:
                            print(err_msg)
                        raise Exception(err_msg) from retry_error
                finally:
                    time.sleep(int(pause_between_retries_ms/1000))
                    
        return wrapper
    return decorator