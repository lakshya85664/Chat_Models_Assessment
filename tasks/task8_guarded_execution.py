
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from providers.provider_factory import (
    create_openai_provider,
    create_gemini_provider,
)
from providers.portability import build_comparison_messages
from guardrails.policies import (
    APIHopLimit,
    TokenBudget,
    FailureQuarantine,
)
from guardrails.execution import GuardedChatExecutor


TRACE_PATH = PROJECT_ROOT / "traces" / "task8_guarded_execution.json"


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not configured.")

    print("=" * 65)
    print("GUARDED EXECUTION - MULTI-PROVIDER")
    print("=" * 65)

    providers = [
        create_openai_provider(),
        create_gemini_provider(),
    ]

    quarantine = FailureQuarantine(
        PROJECT_ROOT / "evidence" / "outputs"
        / "guarded_quarantine.jsonl"
    )

    # Both providers share the same workflow limits.
    executor = GuardedChatExecutor(
        api_hop_limit=APIHopLimit(max_hops=3),
        token_budget=TokenBudget(max_tokens=2000),
        quarantine=quarantine,
        max_output_characters=5000,
    )

    messages = build_comparison_messages()
    results = []

    workflow_start = time.perf_counter()

    for provider in providers:
        print("\n" + "-" * 65)
        print(f"Executing provider: {provider.provider_name}")

        start = time.perf_counter()

        result = executor.invoke(
            provider,
            messages,
            token_reservation=500,
            task=f"task8_{provider.provider_name.lower().replace(' ', '_')}",
        )

        elapsed = time.perf_counter() - start

        result["elapsed_seconds"] = round(elapsed, 4)
        results.append(result)

        print(f"Model: {result['model']}")
        print(f"Response:\n{result['response']}")
        print(f"Status: {result['status']}")
        print(f"Reserved tokens: {result['reserved_tokens']}")
        print(f"Elapsed: {elapsed:.4f} seconds")

    total_elapsed = time.perf_counter() - workflow_start

    trace = {
        "task": "guarded_multi_provider_execution",
        "providers": results,
        "guardrails": {
            "max_api_hops": executor.api_hop_limit.max_hops,
            "api_hops_used": executor.api_hop_limit.used_hops,
            "max_token_budget": executor.token_budget.max_tokens,
            "reserved_tokens_used": executor.token_budget.used_tokens,
            "tokens_remaining": executor.token_budget.remaining(),
            "output_character_limit": executor.max_output_characters,
        },
        "status": "completed",
        "elapsed_seconds": round(total_elapsed, 4),
    }

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with TRACE_PATH.open("w", encoding="utf-8") as file:
        json.dump(trace, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("GUARDED EXECUTION SUMMARY")
    print("=" * 65)
    print(f"Providers completed: {len(results)}")
    print(f"API hops used: {executor.api_hop_limit.used_hops}")
    print(f"Reserved tokens used: {executor.token_budget.used_tokens}")
    print(f"Tokens remaining: {executor.token_budget.remaining()}")
    print(f"Total elapsed: {total_elapsed:.4f} seconds")
    print(f"Trace saved: {TRACE_PATH}")
    print("GUARDED MULTI-PROVIDER EXECUTION COMPLETED")


if __name__ == "__main__":
    main()
