import pytest

from accounting.usage import (
    UsageMetadataError,
    extract_token_usage,
    calculate_cost,
)


class FakeResponse:
    def __init__(self, usage_metadata=None, response_metadata=None):
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


def test_extract_usage_metadata():
    response = FakeResponse(
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }
    )

    result = extract_token_usage(response)

    assert result == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }


def test_extract_openai_response_metadata():
    response = FakeResponse(
        response_metadata={
            "token_usage": {
                "prompt_tokens": 200,
                "completion_tokens": 100,
                "total_tokens": 300,
            }
        }
    )

    result = extract_token_usage(response)

    assert result["input_tokens"] == 200
    assert result["output_tokens"] == 100
    assert result["total_tokens"] == 300


def test_missing_usage_raises_error():
    with pytest.raises(UsageMetadataError):
        extract_token_usage(FakeResponse())


def test_incomplete_usage_raises_error():
    response = FakeResponse(
        usage_metadata={"input_tokens": 10}
    )

    with pytest.raises(UsageMetadataError):
        extract_token_usage(response)


def test_negative_tokens_are_rejected():
    response = FakeResponse(
        usage_metadata={
            "input_tokens": -1,
            "output_tokens": 5,
        }
    )

    with pytest.raises(UsageMetadataError):
        extract_token_usage(response)


def test_inconsistent_total_is_rejected():
    response = FakeResponse(
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 99,
        }
    )

    with pytest.raises(UsageMetadataError):
        extract_token_usage(response)


def test_cost_calculation():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 500_000,
        "total_tokens": 1_500_000,
    }

    result = calculate_cost(
        usage,
        input_price_per_million=0.15,
        output_price_per_million=0.60,
    )

    assert result["input_cost_usd"] == 0.15
    assert result["output_cost_usd"] == 0.30
    assert result["total_cost_usd"] == 0.45
    assert result["currency"] == "USD"


def test_zero_token_cost():
    result = calculate_cost(
        {
            "input_tokens": 0,
            "output_tokens": 0,
        },
        input_price_per_million=0.15,
        output_price_per_million=0.60,
    )

    assert result["total_cost_usd"] == 0


def test_negative_price_is_rejected():
    with pytest.raises(ValueError):
        calculate_cost(
            {"input_tokens": 10, "output_tokens": 5},
            input_price_per_million=-0.15,
            output_price_per_million=0.60,
        )


def test_invalid_token_count_is_rejected():
    with pytest.raises(ValueError):
        calculate_cost(
            {"input_tokens": "10", "output_tokens": 5},
            input_price_per_million=0.15,
            output_price_per_million=0.60,
        )