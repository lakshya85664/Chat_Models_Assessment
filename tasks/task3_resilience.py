
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from resilience.model_executor import resilient_invoke


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    primary = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        timeout=10,
        max_retries=0,
    )

    fallback = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        timeout=10,
        max_retries=0,
    )

    messages = [
        SystemMessage(
            content="Answer briefly and accurately."
        ),
        HumanMessage(
            content="Explain why retries and fallback models improve reliability."
        ),
    ]

    print("=" * 65)
    print("TASK 3 - MODEL RESILIENCE")
    print("=" * 65)

    started = time.perf_counter()

    result = resilient_invoke(
        primary,
        fallback,
        messages,
        timeout_seconds=12,
        max_attempts=2,
        base_delay=0.5,
        max_delay=2.0,
    )

    elapsed = time.perf_counter() - started

    response = result["response"]

    print("Provider used:", result["provider_used"])
    print("Fallback used:", result["fallback_used"])
    print("Response:", response.content)
    print(f"Total elapsed: {elapsed:.4f} seconds")

    trace = {
        "task": "resilience",
        "primary_model": "gpt-4o-mini",
        "fallback_model": "gpt-4o-mini",
        "provider_used": result["provider_used"],
        "fallback_used": result["fallback_used"],
        "response": response.content,
        "elapsed_seconds": round(elapsed, 4),
    }

    trace_path = PROJECT_ROOT / "traces" / "task3_resilience.json"
    trace_path.write_text(
        json.dumps(trace, indent=4),
        encoding="utf-8",
    )

    print("Trace saved:", trace_path)
    print("TASK 3 COMPLETED")


if __name__ == "__main__":
    main()
