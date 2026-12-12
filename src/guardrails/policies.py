
import json
from pathlib import Path
from datetime import datetime, timezone


class GuardrailViolation(ValueError):
    """Raised when a guardrail policy is violated."""


class APIHopLimit:
    """Limits the number of model/API calls in one workflow."""

    def __init__(self, max_hops: int):
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1.")

        self.max_hops = max_hops
        self.used_hops = 0

    def consume(self):
        if self.used_hops >= self.max_hops:
            raise GuardrailViolation("API-hop limit exceeded.")

        self.used_hops += 1
        return self.used_hops

    def remaining(self):
        return self.max_hops - self.used_hops


class TokenBudget:
    """Tracks and enforces a cumulative token budget."""

    def __init__(self, max_tokens: int):
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        self.max_tokens = max_tokens
        self.used_tokens = 0

    def consume(self, tokens: int):
        if isinstance(tokens, bool) or not isinstance(tokens, int):
            raise ValueError("Token count must be an integer.")

        if tokens < 0:
            raise ValueError("Token count cannot be negative.")

        if self.used_tokens + tokens > self.max_tokens:
            raise GuardrailViolation("Token budget exceeded.")

        self.used_tokens += tokens
        return self.used_tokens

    def remaining(self):
        return self.max_tokens - self.used_tokens


def validate_output(
    output,
    *,
    max_characters: int = 10000,
    allowed_types: tuple = (str,),
) -> str:
    """Validate model output before it is accepted."""

    if not isinstance(output, allowed_types):
        raise GuardrailViolation("Output has an unsupported type.")

    if not isinstance(output, str):
        raise GuardrailViolation("Output must be text.")

    if not output.strip():
        raise GuardrailViolation("Output cannot be empty.")

    if len(output) > max_characters:
        raise GuardrailViolation("Output exceeds the character limit.")

    return output.strip()


class FailureQuarantine:
    """Stores failed or rejected outputs in a JSONL file."""

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, *, task: str, reason: str, output=None):
        record = {
            "task": task,
            "reason": reason,
            "output": output,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

        with self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        return record
