
import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from chat_models.messages import (
    build_messages,
    build_order_examples,
)


def test_build_messages_success():
    messages = build_messages([
        {"role": "system", "content": "You are helpful."},
        {"role": "human", "content": "Hello."},
        {"role": "ai", "content": "Hi."},
    ])

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)


def test_message_order_is_preserved():
    messages = build_messages([
        {"role": "system", "content": "System instruction."},
        {"role": "human", "content": "First question."},
        {"role": "ai", "content": "First answer."},
        {"role": "human", "content": "Second question."},
    ])

    assert [message.type for message in messages] == [
        "system",
        "human",
        "ai",
        "human",
    ]


def test_empty_conversation_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_messages([])


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="Unsupported message role"):
        build_messages([
            {"role": "system", "content": "Instruction"},
            {"role": "user", "content": "Hello"},
        ])


def test_conversation_requires_system_first():
    with pytest.raises(ValueError, match="begin with a system"):
        build_messages([
            {"role": "human", "content": "Hello"},
            {"role": "system", "content": "Instruction"},
        ])


def test_conversation_requires_human_message():
    with pytest.raises(ValueError, match="human message"):
        build_messages([
            {"role": "system", "content": "Instruction"},
            {"role": "ai", "content": "Response"},
        ])


def test_empty_message_content_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_messages([
            {"role": "system", "content": "Instruction"},
            {"role": "human", "content": ""},
        ])


def test_order_examples_have_different_final_instructions():
    examples = build_order_examples()

    assert (
        examples["sequence_a"][-1].content
        != examples["sequence_b"][-1].content
    )
