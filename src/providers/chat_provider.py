from abc import ABC, abstractmethod
from typing import Any


class ChatProvider(ABC):
    """Common interface for chat model providers."""

    @abstractmethod
    def invoke(self, messages: list) -> Any:
        """Send messages and return the model response."""
        raise NotImplementedError


class LangChainChatProvider(ChatProvider):
    """Adapter that exposes a common interface for LangChain chat models."""

    def __init__(self, model, provider_name: str, model_name: str):
        self.model = model
        self.provider_name = provider_name
        self.model_name = model_name

    def invoke(self, messages: list) -> Any:
        if not messages:
            raise ValueError("Messages cannot be empty.")

        return self.model.invoke(messages)