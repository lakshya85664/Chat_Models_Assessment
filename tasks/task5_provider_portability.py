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
from providers.portability import compare_providers


TRACE_PATH = PROJECT_ROOT / "traces" / "task5_provider_portability.json"


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not configured.")

    print("=" * 65)
    print("TASK 5 - PROVIDER PORTABILITY")
    print("=" * 65)

    providers = [
        create_openai_provider(),
        create_gemini_provider(),
    ]

    start = time.perf_counter()

    results = compare_providers(providers)

    elapsed = time.perf_counter() - start

    trace = {
        "task": "provider_portability",
        "interface": "ChatProvider",
        "comparison_prompt": (
            "Explain three practical benefits of using a common "
            "interface for multiple AI model providers."
        ),
        "providers": results,
        "provider_count": len(results),
        "elapsed_seconds": round(elapsed, 4),
    }

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with TRACE_PATH.open("w", encoding="utf-8") as file:
        json.dump(trace, file, indent=4, ensure_ascii=False)

    for result in results:
        print("\n" + "-" * 65)
        print(f"Provider: {result['provider']}")
        print(f"Model: {result['model']}")
        print(f"Response:\n{result['response']}")

    print("\n" + "=" * 65)
    print(f"Providers compared: {len(results)}")
    print(f"Total elapsed: {elapsed:.4f} seconds")
    print(f"Trace saved: {TRACE_PATH}")
    print("TASK 5 COMPLETED")


if __name__ == "__main__":
    main()