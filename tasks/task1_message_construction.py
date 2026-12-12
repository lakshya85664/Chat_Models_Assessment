
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from langchain_openai import ChatOpenAI

from chat_models.messages import build_order_examples


MODEL_NAME = "gpt-4o-mini"


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it as an environment variable."
        )

    model = ChatOpenAI(
        model=MODEL_NAME,
        temperature=0,
        timeout=20,
        max_retries=0,
    )

    examples = build_order_examples()

    trace_dir = PROJECT_ROOT / "traces"
    trace_dir.mkdir(exist_ok=True)

    print("=" * 65)
    print("TASK 1 - MESSAGE CONSTRUCTION")
    print("=" * 65)

    results = {}

    for name, messages in examples.items():
        print(f"\n{name.upper()}")
        print("-" * 65)

        for index, message in enumerate(messages, start=1):
            print(
                f"{index}. {message.type.upper()}: "
                f"{message.content}"
            )

        start = time.perf_counter()
        response = model.invoke(messages)
        latency = time.perf_counter() - start

        results[name] = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": message.type,
                    "content": message.content,
                }
                for message in messages
            ],
            "response": response.content,
            "latency_seconds": round(latency, 4),
        }

        print("\nMODEL RESPONSE:")
        print(response.content)
        print(f"Latency: {latency:.4f} seconds")

    trace = {
        "task": "message_construction",
        "model": MODEL_NAME,
        "temperature": 0,
        "results": results,
    }

    trace_path = trace_dir / "task1_message_construction.json"

    trace_path.write_text(
        json.dumps(trace, indent=4, default=str),
        encoding="utf-8",
    )

    print("\nTRACE SAVED:", trace_path)
    print("\nTASK 1 COMPLETED")


if __name__ == "__main__":
    main()
