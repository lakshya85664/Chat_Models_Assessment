
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from guardrails.policies import (
    APIHopLimit,
    TokenBudget,
    GuardrailViolation,
    validate_output,
    FailureQuarantine,
)


def main():
    print("=" * 60)
    print("SHARED GUARDRAILS DEMONSTRATION")
    print("=" * 60)

    quarantine = FailureQuarantine(
        PROJECT_ROOT / "evidence" / "outputs" / "quarantine.jsonl"
    )

    # API-hop limit
    hop_limit = APIHopLimit(max_hops=3)

    for _ in range(3):
        hop_limit.consume()

    try:
        hop_limit.consume()
    except GuardrailViolation as exc:
        print(f"API-hop protection: {exc}")
        quarantine.record(
            task="api_hop_limit",
            reason=str(exc),
        )

    # Token budget
    budget = TokenBudget(max_tokens=1000)
    budget.consume(700)

    try:
        budget.consume(400)
    except GuardrailViolation as exc:
        print(f"Token budget protection: {exc}")
        quarantine.record(
            task="token_budget",
            reason=str(exc),
        )

    # Output validation
    try:
        validate_output("", max_characters=1000)
    except GuardrailViolation as exc:
        print(f"Output validation: {exc}")
        quarantine.record(
            task="output_validation",
            reason=str(exc),
            output="",
        )

    valid_output = validate_output(
        "The model response passed validation."
    )

    print(f"Valid output: {valid_output}")
    print(f"Remaining API hops: {hop_limit.remaining()}")
    print(f"Remaining token budget: {budget.remaining()}")
    print(f"Quarantine file: {quarantine.file_path}")
    print("GUARDRAILS DEMONSTRATION COMPLETED")


if __name__ == "__main__":
    main()
