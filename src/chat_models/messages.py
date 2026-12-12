
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)


MESSAGE_TYPES = {
    "system": SystemMessage,
    "human": HumanMessage,
    "ai": AIMessage,
}


def build_messages(
    conversation: list[dict[str, str]],
) -> list[BaseMessage]:
    """Build a validated LangChain message sequence."""

    if not conversation:
        raise ValueError("Conversation cannot be empty.")

    messages = []

    for item in conversation:
        if not isinstance(item, dict):
            raise TypeError("Each conversation item must be a dictionary.")

        role = item.get("role")
        content = item.get("content")

        if role not in MESSAGE_TYPES:
            raise ValueError(f"Unsupported message role: {role}")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        messages.append(MESSAGE_TYPES[role](content=content))

    if not isinstance(messages[0], SystemMessage):
        raise ValueError("Conversation must begin with a system message.")

    if not any(isinstance(message, HumanMessage) for message in messages):
        raise ValueError("Conversation must contain a human message.")

    return messages


def build_order_examples() -> dict[str, list[BaseMessage]]:
    """Create two conversations with different message ordering."""

    sequence_a = build_messages([
        {
            "role": "system",
            "content": "Follow the latest user instruction carefully.",
        },
        {
            "role": "human",
            "content": "Explain the answer in one sentence.",
        },
        {
            "role": "ai",
            "content": "I will explain the answer in one sentence.",
        },
        {
            "role": "human",
            "content": "What is 2 + 2? Reply with only the number.",
        },
    ])

    sequence_b = build_messages([
        {
            "role": "system",
            "content": "Follow the latest user instruction carefully.",
        },
        {
            "role": "human",
            "content": "What is 2 + 2? Reply with only the number.",
        },
        {
            "role": "ai",
            "content": "The answer is four.",
        },
        {
            "role": "human",
            "content": "Now explain the answer in one sentence.",
        },
    ])

    return {
        "sequence_a": sequence_a,
        "sequence_b": sequence_b,
    }
