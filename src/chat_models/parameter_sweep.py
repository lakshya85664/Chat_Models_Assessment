
from collections import Counter
from statistics import mean, pstdev
from time import perf_counter
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage


DEFAULT_TEMPERATURES = (0.0, 0.7, 1.0)
MAX_API_CALLS = 30


def run_parameter_sweep(
    model_factory: Callable[[float], Any],
    prompt: str,
    runs_per_temperature: int = 10,
    temperatures: tuple[float, ...] = DEFAULT_TEMPERATURES,
) -> dict:
    """Run the same prompt repeatedly at each temperature and measure variance."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if runs_per_temperature < 1:
        raise ValueError("runs_per_temperature must be positive.")

    if not temperatures:
        raise ValueError("At least one temperature is required.")

    if any(not 0.0 <= temperature <= 2.0 for temperature in temperatures):
        raise ValueError("Temperature must be between 0.0 and 2.0.")

    total_calls = len(temperatures) * runs_per_temperature

    if total_calls > MAX_API_CALLS:
        raise ValueError(
            f"API call limit exceeded: {total_calls} > {MAX_API_CALLS}"
        )

    results = {}

    messages = [
        SystemMessage(
            content="Answer creatively and concisely. Use one or two sentences."
        ),
        HumanMessage(content=prompt),
    ]

    for temperature in temperatures:
        model = model_factory(temperature)
        outputs = []
        latencies = []

        for run_number in range(1, runs_per_temperature + 1):
            started = perf_counter()
            response = model.invoke(messages)
            latency = perf_counter() - started

            content = getattr(response, "content", None)

            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model returned empty or invalid content.")

            outputs.append(content.strip())
            latencies.append(round(latency, 4))

        response_counts = Counter(outputs)
        lengths = [len(output.split()) for output in outputs]

        results[str(temperature)] = {
            "temperature": temperature,
            "runs": runs_per_temperature,
            "outputs": outputs,
            "unique_responses": len(response_counts),
            "response_frequencies": dict(response_counts),
            "word_counts": lengths,
            "mean_words": round(mean(lengths), 2),
            "word_count_stddev": round(pstdev(lengths), 2),
            "mean_latency_seconds": round(mean(latencies), 4),
            "latencies_seconds": latencies,
        }

    return {
        "task": "parameter_sweep",
        "prompt": prompt,
        "temperatures": list(temperatures),
        "total_api_calls": total_calls,
        "results": results,
    }
