
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable

from resilience.retry import (
    RetryExhaustedError,
    retry_with_backoff,
)


class ModelExecutionError(RuntimeError):
    pass


class ModelTimeoutError(ModelExecutionError):
    pass


def invoke_with_timeout(
    model: Any,
    messages: list,
    timeout_seconds: float,
):
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(model.invoke, messages)

    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeout as exc:
        future.cancel()
        raise ModelTimeoutError(
            f"Model call exceeded {timeout_seconds} seconds."
        ) from exc
    finally:
        # Do not wait for a timed-out worker to finish.
        executor.shutdown(wait=False, cancel_futures=True)


def resilient_invoke(
    primary_model: Any,
    fallback_model: Any,
    messages: list,
    *,
    timeout_seconds: float = 10.0,
    max_attempts: int = 2,
    base_delay: float = 0.5,
    max_delay: float = 2.0,
    sleep: Callable[[float], None] | None = None,
) -> dict:
    """Try primary with bounded retries, then use fallback."""

    def primary_call():
        return invoke_with_timeout(
            primary_model,
            messages,
            timeout_seconds,
        )

    retry_options = {
        "max_attempts": max_attempts,
        "base_delay": base_delay,
        "max_delay": max_delay,
        "retryable_exceptions": (Exception,),
    }

    if sleep is not None:
        retry_options["sleep"] = sleep

    try:
        response = retry_with_backoff(primary_call, **retry_options)
        return {
            "response": response,
            "provider_used": "primary",
            "fallback_used": False,
        }
    except RetryExhaustedError as primary_error:
        try:
            response = invoke_with_timeout(
                fallback_model,
                messages,
                timeout_seconds,
            )
            return {
                "response": response,
                "provider_used": "fallback",
                "fallback_used": True,
                "primary_error": str(primary_error),
            }
        except Exception as fallback_error:
            raise ModelExecutionError(
                "Both primary and fallback model calls failed."
            ) from fallback_error
