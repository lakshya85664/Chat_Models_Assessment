import pytest

from providers.chat_provider import LangChainChatProvider
from providers.portability import (
    build_comparison_messages,
    compare_providers,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.received_messages = None
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        self.received_messages = messages
        return FakeResponse(self.response)


def test_common_provider_interface():
    model = FakeModel("OpenAI response")

    provider = LangChainChatProvider(
        model=model,
        provider_name="OpenAI",
        model_name="test-model",
    )

    result = provider.invoke(build_comparison_messages())

    assert result.content == "OpenAI response"
    assert model.calls == 1


def test_provider_metadata():
    provider = LangChainChatProvider(
        model=FakeModel("response"),
        provider_name="Google Gemini",
        model_name="gemini-test",
    )

    assert provider.provider_name == "Google Gemini"
    assert provider.model_name == "gemini-test"


def test_empty_messages_rejected():
    provider = LangChainChatProvider(
        model=FakeModel("response"),
        provider_name="OpenAI",
        model_name="test-model",
    )

    with pytest.raises(ValueError):
        provider.invoke([])


def test_comparison_uses_both_providers():
    openai_model = FakeModel("OpenAI answer")
    gemini_model = FakeModel("Gemini answer")

    providers = [
        LangChainChatProvider(
            openai_model, "OpenAI", "gpt-test"
        ),
        LangChainChatProvider(
            gemini_model, "Google Gemini", "gemini-test"
        ),
    ]

    results = compare_providers(providers)

    assert len(results) == 2
    assert results[0]["response"] == "OpenAI answer"
    assert results[1]["response"] == "Gemini answer"


def test_both_providers_receive_same_messages():
    openai_model = FakeModel("OpenAI answer")
    gemini_model = FakeModel("Gemini answer")

    providers = [
        LangChainChatProvider(
            openai_model, "OpenAI", "gpt-test"
        ),
        LangChainChatProvider(
            gemini_model, "Google Gemini", "gemini-test"
        ),
    ]

    compare_providers(providers)

    assert openai_model.received_messages == gemini_model.received_messages


def test_each_provider_invoked_once():
    models = [
        FakeModel("Answer A"),
        FakeModel("Answer B"),
    ]

    providers = [
        LangChainChatProvider(models[0], "OpenAI", "model-a"),
        LangChainChatProvider(models[1], "Gemini", "model-b"),
    ]

    compare_providers(providers)

    assert models[0].calls == 1
    assert models[1].calls == 1


def test_empty_provider_list_rejected():
    with pytest.raises(ValueError):
        compare_providers([])

def test_normalize_gemini_content_blocks():
    from providers.portability import normalize_response_content

    content = [
        {"type": "text", "text": "First paragraph"},
        {"type": "text", "text": "Second paragraph"},
    ]

    result = normalize_response_content(content)

    assert result == "First paragraph\nSecond paragraph"


def test_normalize_string_content():
    from providers.portability import normalize_response_content

    result = normalize_response_content("Normal text response")

    assert result == "Normal text response"