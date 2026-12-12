
from langchain_core.messages import SystemMessage, HumanMessage


def build_comparison_messages():
    """Build the exact same message sequence for both providers."""

    return [
        SystemMessage(
            content=(
                "You are a helpful AI engineering assistant. "
                "Answer clearly and concisely."
            )
        ),
        HumanMessage(
            content=(
                "Explain three practical benefits of using "
                "a common interface for multiple AI model providers."
            )
        ),
    ]


def normalize_response_content(content) -> str:
    """Normalize provider-specific response content to plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and isinstance(
                    block.get("text"), str
                ):
                    text_parts.append(block["text"])

        if text_parts:
            return "\n".join(text_parts)

    raise ValueError("Provider returned an unsupported response format.")


def compare_providers(providers: list) -> list:
    """Invoke multiple providers with the same messages."""

    if not providers:
        raise ValueError("At least one provider is required.")

    messages = build_comparison_messages()
    results = []

    for provider in providers:
        response = provider.invoke(messages)

        results.append({
            "provider": provider.provider_name,
            "model": provider.model_name,
            "response": normalize_response_content(response.content),
        })

    return results
