
# Chat Models Assessment — System Architecture

## 1. Introduction

This document describes the architecture of the Chat Models Assessment project.

The project demonstrates chat-model engineering using LangChain, with support for OpenAI and Google Gemini.

The architecture focuses on:

- Structured message construction.
- Model parameter experimentation.
- Resilient model invocation.
- Token usage and cost accounting.
- Provider portability.
- Request rate limiting.
- Execution guardrails.
- Structured evidence and trace generation.

The implementation follows a modular Python architecture that separates task execution, provider integration, reusable utilities, testing, and evidence storage.

---

## 2. High-Level Architecture

```text
                  USER / TASK INPUT
                         |
                         v
                TASK EXECUTION SCRIPTS
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
     Messages       Provider Layer   Resilience
     Module         / Factory        Module
          |              |              |
          +--------------+--------------+
                         |
                         v
                 CHAT MODEL PROVIDERS
                   /           \
                  v             v
              OpenAI          Gemini
                  \             /
                   \           /
                    v         v
                 MODEL RESPONSES
                         |
                         v
                 USAGE ACCOUNTING
                         |
                         v
                 GUARDED EXECUTION
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
         API Hop     Token Budget  Output
          Limit      Reservation  Validation
             |           |           |
             +-----------+-----------+
                         |
                         v
                FAILURE QUARANTINE
                         |
                         v
                EVIDENCE AND TRACES
                         |
                         v
                STREAMLIT DASHBOARD
```

The architecture represents the main logical components. Individual assessment tasks exercise different parts of this workflow; not every task necessarily passes through every component.

---

## 3. Project Directory Architecture

```text
Chat_Models_Assessment/
│
├── dashboard/
│   └── app.py
│
├── docs/
│   └── architecture.md
│
├── evidence/
│   ├── logs/
│   └── outputs/
│       └── quarantine.jsonl
│
├── src/
│   ├── accounting/
│   │
│   ├── chat_models/
│   │
│   ├── guardrails/
│   │
│   ├── providers/
│   │
│   └── resilience/
│
├── tasks/
│   ├── task1_message_construction.py
│   ├── task2_parameter_sweep.py
│   ├── task3_resilience.py
│   ├── task4_usage_accounting.py
│   ├── task5_provider_portability.py
│   ├── task6_rate_limiter.py
│   ├── task7_guardrails.py
│   └── task8_guarded_execution.py
│
├── tests/
│   └── unit/
│
├── traces/
│   └── task execution JSON files
│
├── .env
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 4. Core Components

### 4.1 Message Construction

Location:

`src/chat_models/messages.py`

Responsibilities:

- Construct System messages.
- Construct Human messages.
- Construct AI messages.
- Validate supported message roles.
- Validate message content.
- Enforce system-first ordering.
- Require at least one Human message.

Message construction separates conversation structure from provider-specific invocation.

### 4.2 Parameter Sweep

Location:

`src/chat_models/parameter_sweep.py`

Responsibilities:

- Execute prompts at different temperature settings.
- Record response variations.
- Calculate unique response counts.
- Record response frequencies.
- Calculate word-count statistics.
- Measure invocation latency.
- Enforce API call limits.

The assessment uses three temperature values:

- 0.0
- 0.7
- 1.0

Each temperature is evaluated with 10 runs.

### 4.3 Provider Abstraction

Locations:

- `src/providers/chat_provider.py`
- `src/providers/provider_factory.py`
- `src/providers/portability.py`

The provider abstraction separates application logic from provider-specific model configuration.

Supported providers:

**OpenAI**
- Model: `gpt-4o-mini`
- Integration: `langchain-openai`

**Google Gemini**
- Model: `gemini-3.5-flash-lite`
- Integration: `langchain-google-genai`

The common interface provides:

- Provider metadata.
- Consistent invocation.
- Shared message input.
- Normalized response content.

This reduces provider-specific logic in the application layer.

### 4.4 Resilience Layer

Locations:

- `src/resilience/retry.py`
- `src/resilience/model_executor.py`

Responsibilities:

- Bounded retries.
- Exponential backoff.
- Optional retry jitter.
- Timeout enforcement.
- Retry exhaustion handling.
- Primary and fallback model invocation.

The retry mechanism limits repeated failures and prevents unlimited retry loops.

The timeout implementation limits how long the caller waits. A Python worker thread cannot forcibly terminate an already-running provider request.

### 4.5 Usage Accounting

Location:

`src/accounting/usage.py`

Responsibilities:

- Extract input token usage.
- Extract output token usage.
- Validate total token counts.
- Support LangChain usage metadata.
- Support OpenAI response metadata.
- Calculate estimated model invocation costs.

The cost calculation uses configured per-million-token pricing constants.

These calculations are estimates and should not be treated as provider billing records.

### 4.6 Rate Limiting

Location:

`src/guardrails/rate_limiter.py`

Responsibilities:

- Track request timestamps.
- Enforce a sliding time window.
- Track available request capacity.
- Queue requests by waiting.
- Measure waiting duration.

The demonstration verifies that requests wait for capacity rather than being immediately rejected.

The current implementation should be reviewed and hardened before production use with high concurrency.

### 4.7 Guardrail Policies

Location:

`src/guardrails/policies.py`

Responsibilities:

- API-hop limit enforcement.
- Token budget enforcement.
- Output validation.
- Output character limits.
- Failure quarantine.

Failure quarantine stores rejected or failed execution records in JSONL format.

Output location:

`evidence/outputs/quarantine.jsonl`

### 4.8 Guarded Execution

Location:

`src/guardrails/execution.py`

The guarded execution component combines the shared guardrail policies with provider invocation.

Execution sequence:

1. Validate incoming messages.
2. Check the API-hop limit.
3. Reserve the requested token budget.
4. Invoke the provider.
5. Normalize the response.
6. Validate the output.
7. Quarantine failures or rejected outputs.
8. Return execution metadata.

Task 8 demonstrates shared API-hop and token-budget controls across OpenAI and Gemini.

Important distinction:

Token reservations are pre-call budget allocations. They are not the same as actual provider-reported token usage.

---

## 5. Assessment Execution Flow

### Task 1 — Message Construction

```text
Conversation Input
       |
       v
Role Validation
       |
       v
Content Validation
       |
       v
Message Ordering
       |
       v
Structured Messages
       |
       v
Model Invocation
```

### Task 2 — Parameter Sweep

```text
Prompt
  |
  v
Temperature Selection
  |
  +------> 0.0
  |
  +------> 0.7
  |
  +------> 1.0
  |
  v
10 Runs Per Temperature
  |
  v
Response Collection
  |
  v
Statistical Analysis
  |
  v
JSON Trace
```

### Task 3 — Resilience

```text
Primary Model
      |
      v
Invoke With Timeout
      |
      v
Success?
  /       \
Yes        No
 |          |
 v          v
Return    Retry With
Result    Backoff
              |
              v
        Attempts Exhausted?
              |
              v
        Fallback Model
```

### Task 4 — Usage Accounting

```text
Model Response
      |
      v
Usage Metadata
      |
      v
Input / Output Tokens
      |
      v
Token Validation
      |
      v
Configured Pricing
      |
      v
Estimated Cost
```

### Task 5 — Provider Portability

```text
Shared Messages
       |
       v
Common Provider Interface
       |
       +------------+
       |            |
       v            v
     OpenAI       Gemini
       |            |
       v            v
    Response     Response
       |            |
       +------------+
             |
             v
      Content Normalization
             |
             v
       Provider Comparison
```

### Task 6 — Rate Limiting

```text
Incoming Request
       |
       v
Check Sliding Window
       |
       v
Capacity Available?
    /        \
  Yes         No
   |           |
   v           v
 Admit       Wait
 Request       |
   |           |
   |           v
   |      Recheck Capacity
   |           |
   +-----------+
         |
         v
   Record Request
```

### Task 7 — Guardrails

```text
Execution Request
       |
       v
API Hop Validation
       |
       v
Token Budget Validation
       |
       v
Output Validation
       |
       v
Failure?
   /       \
 No         Yes
 |           |
 v           v
Accept    Quarantine
```

### Task 8 — Guarded Multi-Provider Execution

```text
Shared Guardrail Objects
          |
          v
     OpenAI Call
          |
          v
     Gemini Call
          |
          v
   Shared API Hop Limit
          |
          v
   Shared Token Budget
          |
          v
   Output Validation
          |
          v
   Execution Trace
```

---

## 6. Configuration and Secrets Management

API keys are loaded from environment variables.

Required variables:

```dotenv
OPENAI_API_KEY=
GOOGLE_API_KEY=
```

The actual `.env` file must remain private.

Security practices:

- Do not hardcode API keys.
- Do not commit `.env`.
- Keep `.env.example` free of real credentials.
- Avoid logging sensitive credentials.
- Validate outputs before accepting them.
- Quarantine failed or invalid outputs.

---

## 7. Evidence and Observability

The project stores execution evidence in two main forms.

### Human-readable logs

Location:

`evidence/logs/`

These logs contain task execution summaries and results.

### Structured JSON traces

Location:

`traces/`

These traces preserve structured execution information, including:

- Task identifiers.
- Provider information.
- Model names.
- Response content.
- API-hop usage.
- Token reservations.
- Execution status.
- Latency.

### Failure quarantine

Location:

`evidence/outputs/quarantine.jsonl`

This file stores structured failure and rejected-output records.

---

## 8. Testing Architecture

Testing is performed with pytest.

Test location:

`tests/unit/`

The complete test suite collected 71 tests.

Recorded results:

| Metric | Result |
|---|---:|
| Tests collected | 71 |
| Passed | 71 |
| Failed | 0 |
| Duration | 0.48 seconds |

Coverage includes:

- Message validation.
- Parameter sweep calculations.
- Provider abstraction.
- Response normalization.
- Retry behavior.
- Timeout behavior.
- Fallback invocation.
- Usage extraction.
- Cost calculations.
- Rate limiting.
- Guardrail policies.
- Guarded execution.

Run tests using:

```cmd
python -m pytest -v
```

---

## 9. Streamlit Dashboard

Location:

`dashboard/app.py`

The dashboard reads locally saved assessment artifacts.

Features:

- Assessment overview.
- JSON trace inspection.
- Evidence log inspection.
- Failure quarantine inspection.
- Evidence downloads.

Run using:

```cmd
streamlit run dashboard\app.py
```

The dashboard does not automatically invoke OpenAI or Gemini.

---

## 10. Design Decisions

### Modular architecture

Each major responsibility is separated into its own module. This improves maintainability and makes unit testing easier.

### Provider abstraction

A common interface allows application code to interact with multiple providers without depending on each provider's response structure.

### Bounded execution

Retry limits, timeouts, API-hop limits, and token reservations help control execution.

### Structured observability

JSON traces and evidence logs make execution behavior easier to inspect and evaluate.

### Failure quarantine

Rejected outputs and execution failures are preserved for review instead of being silently discarded.

---

## 11. Known Limitations

1. Python thread timeouts cannot forcibly terminate an in-flight provider request.
2. Task 3 currently uses the same OpenAI model as primary and fallback; live cross-provider failover was not demonstrated.
3. Guarded execution token reservations are not actual token usage.
4. The rate limiter should be hardened for production high-concurrency workloads.
5. Cost calculations depend on configured price constants and may differ from actual provider billing.
6. Provider quotas, free-tier availability, and data-use terms can change.

---

## 12. Conclusion

The architecture demonstrates a modular approach to chat-model engineering using LangChain.

It combines structured messages, multiple providers, resilience, usage accounting, rate limiting, and execution guardrails.

The project completed 71 automated tests and successful live executions with OpenAI and Google Gemini.

The resulting implementation provides a foundation for developing more reliable, portable, observable, and controlled AI-powered applications.
