
import json
import pytest

from guardrails.policies import (
    APIHopLimit,
    TokenBudget,
    GuardrailViolation,
    validate_output,
    FailureQuarantine,
)


def test_api_hop_limit_allows_requests_within_limit():
    limit = APIHopLimit(max_hops=3)

    assert limit.consume() == 1
    assert limit.consume() == 2
    assert limit.consume() == 3
    assert limit.remaining() == 0


def test_api_hop_limit_blocks_excess_requests():
    limit = APIHopLimit(max_hops=2)

    limit.consume()
    limit.consume()

    with pytest.raises(GuardrailViolation):
        limit.consume()


def test_api_hop_limit_requires_positive_limit():
    with pytest.raises(ValueError):
        APIHopLimit(max_hops=0)


def test_token_budget_tracks_usage():
    budget = TokenBudget(max_tokens=100)

    assert budget.consume(30) == 30
    assert budget.consume(20) == 50
    assert budget.remaining() == 50


def test_token_budget_blocks_excess_usage():
    budget = TokenBudget(max_tokens=100)

    budget.consume(80)

    with pytest.raises(GuardrailViolation):
        budget.consume(21)


def test_token_budget_rejects_negative_tokens():
    budget = TokenBudget(max_tokens=100)

    with pytest.raises(ValueError):
        budget.consume(-1)


def test_token_budget_rejects_non_integer_tokens():
    budget = TokenBudget(max_tokens=100)

    with pytest.raises(ValueError):
        budget.consume(10.5)


def test_valid_output_is_returned():
    result = validate_output("  Valid response  ")

    assert result == "Valid response"


def test_empty_output_is_rejected():
    with pytest.raises(GuardrailViolation):
        validate_output("   ")


def test_oversized_output_is_rejected():
    with pytest.raises(GuardrailViolation):
        validate_output("A" * 101, max_characters=100)


def test_non_string_output_is_rejected():
    with pytest.raises(GuardrailViolation):
        validate_output({"answer": "hello"})


def test_failure_quarantine_records_jsonl(tmp_path):
    path = tmp_path / "quarantine" / "failures.jsonl"

    quarantine = FailureQuarantine(path)

    quarantine.record(
        task="task1",
        reason="Output validation failed",
        output="",
    )

    records = path.read_text(encoding="utf-8").splitlines()

    assert len(records) == 1

    record = json.loads(records[0])

    assert record["task"] == "task1"
    assert record["reason"] == "Output validation failed"
    assert record["output"] == ""
    assert "recorded_at" in record


def test_failure_quarantine_appends_records(tmp_path):
    path = tmp_path / "failures.jsonl"
    quarantine = FailureQuarantine(path)

    quarantine.record(task="task1", reason="First failure")
    quarantine.record(task="task2", reason="Second failure")

    records = path.read_text(encoding="utf-8").splitlines()

    assert len(records) == 2
