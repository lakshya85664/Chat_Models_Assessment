
# Chat Models Assessment

## 1. Project Overview

This project demonstrates practical implementation of chat models using LangChain. It covers message construction, parameter experimentation, resilience, usage accounting, provider portability, rate limiting, and guarded execution.

The project integrates two chat model providers:

- OpenAI — `gpt-4o-mini`
- Google Gemini — `gemini-3.5-flash-lite`

The implementation uses Python 3.13.9 and environment-based API key management.

The main objective is to understand how chat models can be integrated into reliable, portable, measurable, and controlled AI applications.

---

## 2. Assessment Tasks

| Task | Topic | Implementation |
|---|---|---|
| Task 1 | Message Construction | System, Human, and AI message creation and validation |
| Task 2 | Parameter Sweep | Temperature experimentation at 0.0, 0.7, and 1.0 |
| Task 3 | Resilience | Timeout handling, retries, exponential backoff, and fallback |
| Task 4 | Usage Accounting | Token usage extraction and cost calculation |
| Task 5 | Provider Portability | Common interface for OpenAI and Gemini |
| Task 6 | Rate Limiting | Sliding-window rate limiter with queueing |
| Task 7 | Guardrails | API-hop limits, token budgets, output validation, and failure quarantine |
| Task 8 | Guarded Execution | Multi-provider execution with shared guardrails |

### Task 1 — Message Construction

Implemented structured chat message construction using System, Human, and AI messages.

Features:

- Message role validation.
- Content validation.
- System message ordering.
- Human message requirement.
- Message ordering examples.

Evidence:

- `evidence/logs/task1_message_construction.txt`
- `traces/task1_message_construction.json`

### Task 2 — Parameter Sweep

Experimented with three temperature settings:

- Temperature 0.0
- Temperature 0.7
- Temperature 1.0

Each temperature was tested with 10 runs, resulting in 30 API calls.

Metrics recorded:

- Unique responses.
- Response frequencies.
- Word counts.
- Average word count.
- Word count standard deviation.
- Response latency.

Saved experiment results:

| Temperature | Unique Responses | Mean Words | Word Count SD |
|---|---:|---:|---:|
| 0.0 | 5 | 37.5 | 1.28 |
| 0.7 | 10 | 39.5 | 3.44 |
| 1.0 | 10 | 44.6 | 10.0 |

These are observations from the recorded experiment, not a general quality ranking.

Evidence:

- `evidence/logs/task2_parameter_sweep.txt`
- `traces/task2_parameter_sweep.json`

### Task 3 — Resilience

Implemented resilience mechanisms for model execution.

Features:

- Bounded retry mechanism.
- Exponential backoff.
- Optional jitter.
- Timeout handling.
- Primary and fallback model invocation.
- Retry exhaustion handling.

The fallback mechanism was tested using controlled test doubles. The live primary execution succeeded, so a real fallback was not triggered.

Evidence:

- `evidence/logs/task3_resilience.txt`
- `traces/task3_resilience.json`

### Task 4 — Usage Accounting

Implemented token usage extraction and cost calculation.

Features:

- Input token extraction.
- Output token extraction.
- Total token validation.
- OpenAI response metadata support.
- LangChain usage metadata support.
- Estimated API cost calculation.

Recorded execution:

| Metric | Result |
|---|---:|
| Input tokens | 26 |
| Output tokens | 101 |
| Total tokens | 127 |
| Estimated cost | $0.0000645 |

Cost is an estimate based on the configured price constants, not a provider invoice.

Evidence:

- `evidence/logs/task4_usage_accounting.txt`
- `traces/task4_usage_accounting.json`

### Task 5 — Provider Portability

Implemented a common interface for multiple chat model providers.

Providers:

- OpenAI
- Google Gemini

Features:

- Shared provider abstraction.
- Provider factory.
- Common message construction.
- Response normalization.
- Provider comparison.

Both providers completed live execution successfully.

Evidence:

- `evidence/logs/task5_provider_portability.txt`
- `traces/task5_provider_portability.json`

### Task 6 — Rate Limiting

Implemented a sliding-window rate limiter.

Features:

- Request capacity tracking.
- Request timestamps.
- Expiration of older requests.
- Queueing through waiting when capacity is exhausted.
- Waiting-time measurement.

The demonstration admitted two requests immediately and queued the next request until capacity became available.

Evidence:

- `evidence/logs/task6_rate_limiter.txt`

### Task 7 — Guardrails

Implemented reusable execution guardrails.

Features:

- API-hop limits.
- Token budget enforcement.
- Output validation.
- Output character limits.
- Failure quarantine.
- JSONL evidence recording.

Quarantine records are stored in:

`evidence/outputs/quarantine.jsonl`

Evidence:

- `evidence/logs/task7_guardrails.txt`

### Task 8 — Guarded Multi-Provider Execution

Integrated guarded execution with both OpenAI and Google Gemini.

The same shared guardrail objects were used for both providers.

Recorded results:

| Metric | Result |
|---|---:|
| Providers completed | 2 |
| API hops used | 2 |
| Maximum API hops | 3 |
| Token budget | 2,000 |
| Tokens reserved | 1,000 |
| Tokens remaining | 1,000 |
| Output validation | Both accepted |

The 500-token reservation for each provider is a pre-call reservation, not actual provider-reported token usage.

Evidence:

- `evidence/logs/task8_guarded_execution.txt`
- `traces/task8_guarded_execution.json`

---

## 3. Technology Stack

| Technology | Version / Usage |
|---|---|
| Python | 3.13.9 |
| LangChain | 1.6.0 |
| langchain-core | 1.9.4 |
| langchain-openai | 1.8.9 |
| langchain-community | 0.4.2 |
| langchain-google-genai | 4.6.0 |
| Pydantic | 2.14.4 |
| pytest | 9.2.0 |
| Streamlit | 1.68.0 |
| python-dotenv | 1.2.4 |

---

## 4. Project Structure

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
│   │   ├── task1_message_construction.txt
│   │   ├── task2_parameter_sweep.txt
│   │   ├── task3_resilience.txt
│   │   ├── task4_usage_accounting.txt
│   │   ├── task5_provider_portability.txt
│   │   ├── task6_rate_limiter.txt
│   │   ├── task7_guardrails.txt
│   │   └── task8_guarded_execution.txt
│   │
│   └── outputs/
│       └── quarantine.jsonl
│
├── src/
│   ├── accounting/
│   ├── chat_models/
│   ├── guardrails/
│   ├── providers/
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
│   ├── task1_message_construction.json
│   ├── task2_parameter_sweep.json
│   ├── task3_resilience.json
│   ├── task4_usage_accounting.json
│   ├── task5_provider_portability.json
│   └── task8_guarded_execution.json
│
├── .env
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 5. Installation and Setup

### Step 1 — Navigate to the project

```cmd
cd /d E:\Tayana_Projects\Langchain_For_Agent_Engineering\Chat_Models_Assessment
```

### Step 2 — Activate the virtual environment

```cmd
.venv\Scripts\activate
```

### Step 3 — Install dependencies

```cmd
pip install -r requirements.txt
```

### Step 4 — Verify dependencies

```cmd
pip check
```

Expected result:

```text
No broken requirements found.
```

### Step 5 — Configure environment variables

Create a `.env` file in the project root.

```dotenv
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
```

Never commit the actual `.env` file or expose API keys in source code, logs, screenshots, or traces.

The `.env.example` file should contain only empty placeholders.

---

## 6. Running Assessment Tasks

Run individual tasks from the project root.

```cmd
python tasks\task1_message_construction.py
python tasks\task2_parameter_sweep.py
python tasks\task3_resilience.py
python tasks\task4_usage_accounting.py
python tasks\task5_provider_portability.py
python tasks\task6_rate_limiter.py
python tasks\task7_guardrails.py
python tasks\task8_guarded_execution.py
```

Some tasks make live model API calls.

In particular:

- Task 2 performs 30 API calls.
- Task 5 calls OpenAI and Gemini.
- Task 8 calls OpenAI and Gemini.

Check provider quotas and usage limits before rerunning these tasks.

---

## 7. Running Automated Tests

Run the complete test suite:

```cmd
python -m pytest -v
```

### Final Test Results

| Metric | Result |
|---|---:|
| Total tests | 71 |
| Passed | 71 |
| Failed | 0 |
| Execution time | 0.48 seconds |

All eight test modules passed.

The tests cover:

- Message construction.
- Parameter sweep.
- Provider portability.
- Rate limiting.
- Retry strategies.
- Timeout handling.
- Usage accounting.
- Guardrail policies.
- Guarded execution.

---

## 8. Running the Streamlit Dashboard

The project includes a local Streamlit dashboard.

Run:

```cmd
streamlit run dashboard\app.py
```

Dashboard features:

- Assessment overview.
- JSON trace viewer.
- Evidence log viewer.
- Failure quarantine viewer.
- Downloadable evidence files.

The dashboard reads existing project artifacts and does not make OpenAI or Gemini API calls.

---

## 9. Architecture Overview

The project follows a modular architecture.

1. Task scripts provide independent execution entry points.
2. Message utilities validate and construct chat messages.
3. Provider adapters provide a common interface for multiple providers.
4. Resilience utilities manage retries, timeouts, and fallback execution.
5. Accounting utilities extract token usage and estimate cost.
6. Guardrail utilities enforce API-hop limits, token reservations, output validation, and failure quarantine.
7. Evidence logs and JSON traces preserve execution results.
8. Automated tests verify the implementation.

See `docs/architecture.md` for the detailed architecture.

---

## 10. Important Implementation Limitations

- Token reservations are pre-call budget allocations, not actual provider-reported token usage.
- A Python thread timeout cannot forcibly terminate an API request already executing in its worker thread.
- Task 3 currently uses the same OpenAI model for primary and fallback. Fallback orchestration is unit-tested, but a live cross-provider fallback was not demonstrated.
- The rate limiter passed its sequential queueing tests. Its synchronization design should be reviewed before production high-concurrency use.
- Cost calculations are estimates based on configured price constants.
- Gemini free-tier availability, quotas, and data-use terms are governed by Google and can change.

---

## 11. Evidence and Deliverables

The project retains:

- Source implementation under `src/`.
- Task scripts under `tasks/`.
- Automated tests under `tests/`.
- Execution logs under `evidence/logs/`.
- Quarantine records under `evidence/outputs/`.
- Structured JSON traces under `traces/`.
- Streamlit dashboard under `dashboard/`.
- Architecture documentation under `docs/`.
- Final assessment PDF report.

These artifacts support reproducibility and assessment review.

---

## 12. Reflection

This assessment helped me understand that working with chat models involves more than sending a prompt and displaying a response. Reliable applications need explicit message structure, controlled experimentation, resilience, usage visibility, provider abstraction, and execution guardrails. The message-construction task showed how role order and validation influence model behavior. The parameter sweep demonstrated that increasing temperature can increase response diversity, although the observed outputs also vary in length and wording and do not guarantee better quality. The resilience exercise highlighted the value of bounded retries, backoff, timeouts, and fallback logic, while also exposing the limitation that a thread timeout cannot forcibly stop an in-flight provider request. Usage accounting connected model responses to measurable token consumption and estimated cost. Provider portability showed how a shared interface can reduce provider-specific application code, while response normalization remains necessary because providers may return different content structures. Finally, rate limiting and guarded execution introduced practical controls for request volume, token reservations, output validation, and failure quarantine. The complete automated suite passed 71 tests, and live calls were completed against OpenAI and Gemini. A key lesson is to distinguish tested behavior from behavior observed in a live run: fallback logic was unit-tested, but the live primary request succeeded, and token reservations are not the same as actual token usage. These distinctions make the evidence more honest and the implementation easier to evaluate. Overall, the project strengthened my understanding of building chat-model integrations that are measurable, portable, and safer to operate.

---

## 13. Conclusion

The Chat Models Assessment demonstrates practical experience with LangChain chat models, multiple providers, structured experimentation, resilience, usage accounting, rate limiting, and execution guardrails.

The project successfully completed 71 automated tests and live model executions with OpenAI and Google Gemini.

It provides a foundation for developing more reliable, portable, and controlled AI-powered applications.
