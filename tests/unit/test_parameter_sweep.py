
import pytest

from langchain_core.messages import AIMessage

from chat_models.parameter_sweep import run_parameter_sweep


class FakeModel:
    def __init__(self, temperature):
        self.temperature = temperature
        self.counter = 0

    def invoke(self, messages):
        self.counter += 1
        return AIMessage(
            content=f"Response {self.counter} at temperature {self.temperature}"
        )


def fake_factory(temperature):
    return FakeModel(temperature)


def test_parameter_sweep_runs_all_temperatures():
    report = run_parameter_sweep(
        fake_factory,
        "Explain information retrieval.",
        runs_per_temperature=2,
        temperatures=(0.0, 0.7, 1.0),
    )

    assert report["total_api_calls"] == 6
    assert len(report["results"]) == 3


def test_parameter_sweep_records_unique_responses():
    report = run_parameter_sweep(
        fake_factory,
        "Explain AI.",
        runs_per_temperature=3,
        temperatures=(0.0,),
    )

    assert report["results"]["0.0"]["unique_responses"] == 3


def test_parameter_sweep_records_word_statistics():
    report = run_parameter_sweep(
        fake_factory,
        "Explain AI.",
        runs_per_temperature=2,
        temperatures=(0.7,),
    )

    result = report["results"]["0.7"]

    assert len(result["word_counts"]) == 2
    assert result["mean_words"] > 0
    assert result["word_count_stddev"] >= 0


def test_empty_prompt_is_rejected():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        run_parameter_sweep(fake_factory, "")


def test_zero_runs_are_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        run_parameter_sweep(
            fake_factory,
            "Explain AI.",
            runs_per_temperature=0,
        )


def test_invalid_temperature_is_rejected():
    with pytest.raises(ValueError, match="between 0.0 and 2.0"):
        run_parameter_sweep(
            fake_factory,
            "Explain AI.",
            temperatures=(3.0,),
        )


def test_api_call_limit_is_enforced():
    with pytest.raises(ValueError, match="API call limit exceeded"):
        run_parameter_sweep(
            fake_factory,
            "Explain AI.",
            runs_per_temperature=11,
            temperatures=(0.0, 0.7, 1.0),
        )
