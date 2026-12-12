from typing import Any


class UsageMetadataError(ValueError):
    """Raised when a model response does not contain valid token usage."""


def _read_value(source: Any, key: str):
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def extract_token_usage(response: Any) -> dict:
    """
    Extract token counts from a LangChain AIMessage.

    Supports:
    - AIMessage.usage_metadata
    - AIMessage.response_metadata["token_usage"]
    """

    usage = _read_value(response, "usage_metadata")

    if not usage:
        metadata = _read_value(response, "response_metadata") or {}
        usage = _read_value(metadata, "token_usage")

    if not usage:
        raise UsageMetadataError(
            "The model response does not contain token usage metadata."
        )

    input_tokens = _read_value(usage, "input_tokens")
    output_tokens = _read_value(usage, "output_tokens")

    # Support OpenAI's response_metadata token_usage format.
    if input_tokens is None:
        input_tokens = _read_value(usage, "prompt_tokens")

    if output_tokens is None:
        output_tokens = _read_value(usage, "completion_tokens")

    if input_tokens is None or output_tokens is None:
        raise UsageMetadataError("Input or output token count is missing.")

    if (
        isinstance(input_tokens, bool)
        or isinstance(output_tokens, bool)
        or not isinstance(input_tokens, int)
        or not isinstance(output_tokens, int)
    ):
        raise UsageMetadataError("Token counts must be integers.")

    if input_tokens < 0 or output_tokens < 0:
        raise UsageMetadataError("Token counts cannot be negative.")

    total_tokens = input_tokens + output_tokens

    reported_total = _read_value(usage, "total_tokens")
    if reported_total is None:
        reported_total = _read_value(usage, "total_tokens")

    if reported_total is not None:
        if (
            isinstance(reported_total, bool)
            or not isinstance(reported_total, int)
            or reported_total != total_tokens
        ):
            raise UsageMetadataError("Reported total token count is inconsistent.")

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def calculate_cost(
    usage: dict,
    *,
    input_price_per_million: float,
    output_price_per_million: float,
) -> dict:
    """Calculate estimated USD cost from token usage and model rates."""

    for price in (input_price_per_million, output_price_per_million):
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            raise ValueError("Token prices must be numeric.")
        if price < 0:
            raise ValueError("Token prices cannot be negative.")

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")

    if (
        isinstance(input_tokens, bool)
        or isinstance(output_tokens, bool)
        or not isinstance(input_tokens, int)
        or not isinstance(output_tokens, int)
        or input_tokens < 0
        or output_tokens < 0
    ):
        raise ValueError("Usage must contain valid non-negative integer token counts.")

    input_cost = input_tokens * input_price_per_million / 1_000_000
    output_cost = output_tokens * output_price_per_million / 1_000_000
    total_cost = input_cost + output_cost

    return {
        "input_cost_usd": round(input_cost, 10),
        "output_cost_usd": round(output_cost, 10),
        "total_cost_usd": round(total_cost, 10),
        "currency": "USD",
    }