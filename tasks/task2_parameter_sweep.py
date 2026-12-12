
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from langchain_openai import ChatOpenAI

from chat_models.parameter_sweep import run_parameter_sweep


MODEL_NAME = "gpt-4o-mini"

PROMPT = (
    "Describe an imaginative metaphor for how an AI assistant "
    "organizes and retrieves information. Use one or two sentences."
)


def model_factory(temperature: float):
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        timeout=20,
        max_retries=0,
    )


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it as an environment variable."
        )

    print("=" * 65)
    print("TASK 2 - PARAMETER SWEEP")
    print("=" * 65)

    report = run_parameter_sweep(
        model_factory=model_factory,
        prompt=PROMPT,
        runs_per_temperature=10,
        temperatures=(0.0, 0.7, 1.0),
    )

    for temperature, data in report["results"].items():
        print(f"\nTEMPERATURE: {temperature}")
        print("-" * 65)

        for index, output in enumerate(data["outputs"], start=1):
            print(f"Run {index}: {output}")

        print("\nMEASUREMENTS")
        print(f"Runs: {data['runs']}")
        print(f"Unique responses: {data['unique_responses']}")
        print(f"Mean words: {data['mean_words']}")
        print(f"Word-count standard deviation: {data['word_count_stddev']}")
        print(f"Mean latency: {data['mean_latency_seconds']} seconds")

    trace_dir = PROJECT_ROOT / "traces"
    trace_dir.mkdir(exist_ok=True)

    trace_path = trace_dir / "task2_parameter_sweep.json"

    trace_path.write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                **report,
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nTOTAL API CALLS:", report["total_api_calls"])
    print("TRACE SAVED:", trace_path)
    print("\nTASK 2 COMPLETED")


if __name__ == "__main__":
    main()
