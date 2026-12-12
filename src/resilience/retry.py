
import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class RetryExhaustedError(RuntimeError):
    pass


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 4.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
    jitter: bool = False,
) -> T:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    if base_delay < 0 or max_delay < 0:
        raise ValueError("Retry delays cannot be negative.")

    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except retryable_exceptions as exc:
            if attempt == max_attempts:
                raise RetryExhaustedError(
                    f"Operation failed after {max_attempts} attempts."
                ) from exc

            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)

            if jitter and delay:
                delay = random.uniform(0, delay)

            sleep(delay)

    raise RetryExhaustedError("Operation could not be completed.")
