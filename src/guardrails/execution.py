
from guardrails.policies import (
    APIHopLimit,
    TokenBudget,
    GuardrailViolation,
    validate_output,
    FailureQuarantine,
)


def normalize_content(content) -> str:
    """Convert supported provider response formats into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)

        if parts:
            return "\n".join(parts)

    raise GuardrailViolation("Unsupported model response content format.")


class GuardedChatExecutor:
    """Execute model requests through shared safety guardrails."""

    def __init__(
        self,
        *,
        api_hop_limit: APIHopLimit,
        token_budget: TokenBudget,
        quarantine: FailureQuarantine,
        max_output_characters: int = 10000,
    ):
        self.api_hop_limit = api_hop_limit
        self.token_budget = token_budget
        self.quarantine = quarantine
        self.max_output_characters = max_output_characters

    def invoke(
        self,
        provider,
        messages,
        *,
        token_reservation: int,
        task: str = "guarded_invocation",
    ) -> dict:
        """Invoke a provider only after checking the configured limits.

        token_reservation is a conservative allowance for the request.
        The reservation is charged before the provider is invoked.
        """

        if (
            isinstance(token_reservation, bool)
            or not isinstance(token_reservation, int)
            or token_reservation < 1
        ):
            raise ValueError(
                "token_reservation must be a positive integer."
            )

        if not messages:
            raise ValueError("Messages cannot be empty.")

        # Preflight both limits before consuming either allowance.
        if self.api_hop_limit.remaining() < 1:
            error = GuardrailViolation("API-hop limit exceeded.")
            self.quarantine.record(
                task=task,
                reason=str(error),
            )
            raise error

        if self.token_budget.remaining() < token_reservation:
            error = GuardrailViolation("Token budget exceeded.")
            self.quarantine.record(
                task=task,
                reason=str(error),
            )
            raise error

        self.api_hop_limit.consume()
        self.token_budget.consume(token_reservation)

        try:
            response = provider.invoke(messages)

            content = normalize_content(response.content)

            validated = validate_output(
                content,
                max_characters=self.max_output_characters,
            )

            return {
                "task": task,
                "provider": getattr(provider, "provider_name", "unknown"),
                "model": getattr(provider, "model_name", "unknown"),
                "response": validated,
                "reserved_tokens": token_reservation,
                "api_hops_used": self.api_hop_limit.used_hops,
                "tokens_remaining": self.token_budget.remaining(),
                "status": "accepted",
            }

        except Exception as exc:
            self.quarantine.record(
                task=task,
                reason=f"{type(exc).__name__}: {exc}",
            )
            raise
