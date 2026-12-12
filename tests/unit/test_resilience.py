
import time

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage

from resilience.retry import (
    RetryExhaustedError,
    retry_with_backoff,
)
from resilience.model_executor import (
    ModelTimeoutError,
    invoke_with_timeout,
    resilient_invoke,
)


class FakeModel:
    def __init__(self, response="success", should_fail=False, delay=0):
        self.response = response
        self.should_fail = should_fail
        self.delay = delay
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.should_fail:
            raise RuntimeError("Simulated provider failure.")
        return AIMessage(content=self.response)


def test_retry_succeeds_without_retry():
    model = FakeModel()
    result = retry_with_backoff(
        lambda: model.invoke([]),
        sleep=lambda _: None,
    )
    assert result.content == "success"
    assert model.calls == 1


def test_retry_exhaustion_is_bounded():
    model = FakeModel(should_fail=True)

    with pytest.raises(RetryExhaustedError):
        retry_with_backoff(
            lambda: model.invoke([]),
            max_attempts=3,
            sleep=lambda _: None,
        )

    assert model.calls == 3


def test_exponential_backoff_delays():
    delays = []
    attempts = {"count": 0}

    def operation():
        attempts["count"] += 1
        if attempts["count"] < 4:
            raise RuntimeError("Temporary failure")
        return "done"

    result = retry_with_backoff(
        operation,
        max_attempts=4,
        base_delay=0.5,
        max_delay=2.0,
        sleep=delays.append,
    )

    assert result == "done"
    assert delays == [0.5, 1.0, 2.0]


def test_timeout_rejects_slow_model():
    model = FakeModel(delay=0.2)

    with pytest.raises(ModelTimeoutError):
        invoke_with_timeout(
            model,
            [HumanMessage(content="Hello")],
            timeout_seconds=0.02,
        )


def test_timeout_configuration_must_be_positive():
    model = FakeModel()

    with pytest.raises(ValueError, match="positive"):
        invoke_with_timeout(model, [], timeout_seconds=0)


def test_resilient_invoke_uses_primary():
    primary = FakeModel("primary response")
    fallback = FakeModel("fallback response")

    result = resilient_invoke(
        primary,
        fallback,
        [],
        sleep=lambda _: None,
    )

    assert result["provider_used"] == "primary"
    assert result["fallback_used"] is False
    assert result["response"].content == "primary response"
    assert fallback.calls == 0


def test_resilient_invoke_uses_fallback_after_primary_fails():
    primary = FakeModel(should_fail=True)
    fallback = FakeModel("fallback response")

    result = resilient_invoke(
        primary,
        fallback,
        [],
        max_attempts=2,
        sleep=lambda _: None,
    )

    assert result["provider_used"] == "fallback"
    assert result["fallback_used"] is True
    assert result["response"].content == "fallback response"
    assert primary.calls == 2
    assert fallback.calls == 1
