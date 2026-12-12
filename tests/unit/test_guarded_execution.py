
import pytest

from guardrails.policies import (
    APIHopLimit,
    TokenBudget,
    FailureQuarantine,
    GuardrailViolation,
)
from guardrails.execution import GuardedChatExecutor


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeProvider:
    provider_name = "Fake Provider"
    model_name = "fake-model"

    def __init__(self, content="Valid response", should_fail=False):
        self.content = content
        self.should_fail = should_fail
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1

        if self.should_fail:
            raise RuntimeError("Simulated provider failure")

        return FakeResponse(self.content)


@pytest.fixture
def executor(tmp_path):
    return GuardedChatExecutor(
        api_hop_limit=APIHopLimit(max_hops=3),
        token_budget=TokenBudget(max_tokens=1000),
        quarantine=FailureQuarantine(
            tmp_path / "quarantine.jsonl"
        ),
        max_output_characters=100,
    )


def test_guarded_execution_accepts_valid_response(executor):
    provider = FakeProvider()

    result = executor.invoke(
        provider,
        ["test message"],
        token_reservation=100,
    )

    assert result["status"] == "accepted"
    assert result["response"] == "Valid response"
    assert result["reserved_tokens"] == 100
    assert provider.calls == 1


def test_guarded_execution_consumes_api_hop(executor):
    provider = FakeProvider()

    executor.invoke(
        provider,
        ["test message"],
        token_reservation=100,
    )

    assert executor.api_hop_limit.used_hops == 1


def test_guarded_execution_consumes_token_reservation(executor):
    provider = FakeProvider()

    executor.invoke(
        provider,
        ["test message"],
        token_reservation=100,
    )

    assert executor.token_budget.used_tokens == 100


def test_api_hop_limit_blocks_provider_call(executor):
    provider = FakeProvider()

    for _ in range(3):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=10,
        )

    with pytest.raises(GuardrailViolation):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=10,
        )

    assert provider.calls == 3


def test_token_budget_blocks_provider_call(executor):
    provider = FakeProvider()

    with pytest.raises(GuardrailViolation):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=1001,
        )

    assert provider.calls == 0


def test_empty_output_is_quarantined(executor, tmp_path):
    provider = FakeProvider(content="")

    with pytest.raises(GuardrailViolation):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=50,
            task="empty_output_test",
        )

    records = (
        tmp_path / "quarantine.jsonl"
    ).read_text(encoding="utf-8")

    assert "empty_output_test" in records
    assert "Output cannot be empty" in records


def test_oversized_output_is_quarantined(executor, tmp_path):
    provider = FakeProvider(content="X" * 101)

    with pytest.raises(GuardrailViolation):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=50,
            task="oversized_output_test",
        )

    records = (
        tmp_path / "quarantine.jsonl"
    ).read_text(encoding="utf-8")

    assert "oversized_output_test" in records
    assert "character limit" in records


def test_provider_failure_is_quarantined(executor, tmp_path):
    provider = FakeProvider(should_fail=True)

    with pytest.raises(RuntimeError):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=50,
            task="provider_failure_test",
        )

    records = (
        tmp_path / "quarantine.jsonl"
    ).read_text(encoding="utf-8")

    assert "provider_failure_test" in records
    assert "Simulated provider failure" in records


def test_invalid_reservation_is_rejected(executor):
    provider = FakeProvider()

    with pytest.raises(ValueError):
        executor.invoke(
            provider,
            ["test message"],
            token_reservation=0,
        )

    assert provider.calls == 0


def test_empty_messages_are_rejected(executor):
    provider = FakeProvider()

    with pytest.raises(ValueError):
        executor.invoke(
            provider,
            [],
            token_reservation=50,
        )

    assert provider.calls == 0


def test_gemini_style_content_is_normalized(executor):
    provider = FakeProvider(
        content=[
            {"type": "text", "text": "First paragraph"},
            {"type": "text", "text": "Second paragraph"},
        ]
    )

    result = executor.invoke(
        provider,
        ["test message"],
        token_reservation=100,
    )

    assert result["response"] == (
        "First paragraph\nSecond paragraph"
    )
