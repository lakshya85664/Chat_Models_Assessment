import json
import os
import sys
import time
from pathlib import Path

# Make the project's src directory available when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from accounting.usage import extract_token_usage, calculate_cost


TRACE_PATH = PROJECT_ROOT / "traces" / "task4_usage_accounting.json"

MODEL_NAME = "gpt-4o-mini"

# OpenAI standard prices per 1 million tokens.
INPUT_PRICE_PER_MILLION = 0.15
OUTPUT_PRICE_PER_MILLION = 0.60

MODEL_NAME = "gpt-4o-mini"

# OpenAI published standard prices per 1 million tokens.
INPUT_PRICE_PER_MILLION = 0.15
OUTPUT_PRICE_PER_MILLION = 0.60


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    print("=" * 65)
    print("TASK 4 - USAGE ACCOUNTING")
    print("=" * 65)

    model = ChatOpenAI(
        model=MODEL_NAME,
        temperature=0,
        timeout=20,
        max_retries=0,
    )

    prompt = (
        "Explain in three short bullet points why token usage "
        "and API cost tracking matter in production AI systems."
    )

    start = time.perf_counter()

    response = model.invoke(prompt)

    elapsed = time.perf_counter() - start

    usage = extract_token_usage(response)

    cost = calculate_cost(
        usage,
        input_price_per_million=INPUT_PRICE_PER_MILLION,
        output_price_per_million=OUTPUT_PRICE_PER_MILLION,
    )

    result = {
        "task": "usage_accounting",
        "model": MODEL_NAME,
        "response": response.content,
        "usage": usage,
        "pricing": {
            "input_price_per_million_usd": INPUT_PRICE_PER_MILLION,
            "output_price_per_million_usd": OUTPUT_PRICE_PER_MILLION,
        },
        "cost": cost,
        "elapsed_seconds": round(elapsed, 4),
    }

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with TRACE_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print(f"Model: {MODEL_NAME}")
    print(f"Response:\n{response.content}")
    print("-" * 65)
    print(f"Input tokens:  {usage['input_tokens']}")
    print(f"Output tokens: {usage['output_tokens']}")
    print(f"Total tokens:  {usage['total_tokens']}")
    print(f"Input cost:    ${cost['input_cost_usd']:.10f}")
    print(f"Output cost:   ${cost['output_cost_usd']:.10f}")
    print(f"Total cost:    ${cost['total_cost_usd']:.10f}")
    print(f"Elapsed time:  {elapsed:.4f} seconds")
    print(f"Trace saved:   {TRACE_PATH}")
    print("TASK 4 COMPLETED")


if __name__ == "__main__":
    main()