
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACES_DIR = PROJECT_ROOT / "traces"
LOGS_DIR = PROJECT_ROOT / "evidence" / "logs"

QUARANTINE_FILE = (
    PROJECT_ROOT
    / "evidence"
    / "outputs"
    / "quarantine.jsonl"
)


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Chat Models Assessment",
    page_icon="🤖",
    layout="wide",
)


# ---------------------------------------------------------
# DATA LOADING FUNCTIONS
# ---------------------------------------------------------

def load_json(path: Path) -> Any:
    """Load JSON safely."""

    try:
        return json.loads(
            path.read_text(encoding="utf-8-sig")
        )

    except Exception as exc:
        return {
            "_read_error": str(exc)
        }


def load_jsonl(path: Path) -> list[Any]:
    """Load JSONL records safely."""

    records = []

    try:
        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for line_number, line in enumerate(
            lines,
            start=1
        ):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:

                records.append({
                    "_parse_error": (
                        f"Line {line_number}: {exc}"
                    ),
                    "_raw_line": line
                })

    except OSError as exc:

        return [{
            "_read_error": str(exc)
        }]

    return records


def discover_files(
    folder: Path,
    suffix: str
) -> list[Path]:
    """Find files with a particular extension."""

    if not folder.exists():
        return []

    return sorted(
        [
            path
            for path in folder.glob(f"*{suffix}")
            if path.is_file()
        ],
        key=lambda path: path.name.lower()
    )


def as_number(value: Any) -> float | None:
    """Convert numeric values safely."""

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    return None


# ---------------------------------------------------------
# TRACE PROCESSING
# ---------------------------------------------------------

def extract_task_name(
    data: Any,
    fallback: str
) -> str:

    if isinstance(data, dict):

        for key in (
            "task",
            "name",
            "assessment",
            "title"
        ):

            value = data.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

    return fallback


def summarize_trace(data: Any) -> dict[str, Any]:
    """Extract common information from JSON traces."""

    summary = {}

    if not isinstance(data, dict):
        return summary

    summary["status"] = data.get("status")

    summary["elapsed_seconds"] = as_number(
        data.get("elapsed_seconds")
    )

    guardrails = data.get("guardrails")

    if isinstance(guardrails, dict):

        keys = [
            "max_api_hops",
            "api_hops_used",
            "max_token_budget",
            "reserved_tokens_used",
            "tokens_remaining",
            "output_character_limit"
        ]

        for key in keys:

            if key in guardrails:
                summary[key] = guardrails[key]

    providers = data.get("providers")

    if isinstance(providers, list):

        summary["provider_count"] = len(providers)

        summary["providers"] = [
            {
                "provider": item.get("provider"),
                "model": item.get("model"),
                "status": item.get("status"),
                "elapsed_seconds": item.get(
                    "elapsed_seconds"
                ),
                "reserved_tokens": item.get(
                    "reserved_tokens"
                )
            }
            for item in providers
            if isinstance(item, dict)
        ]

    return summary


# ---------------------------------------------------------
# DASHBOARD HEADER
# ---------------------------------------------------------

st.title("🤖 Chat Models Assessment")

st.caption(
    "Local assessment dashboard | "
    "LangChain | OpenAI | Google Gemini"
)

st.info(
    "This dashboard reads saved JSON traces and evidence "
    "logs only. It does not make model API calls."
)


# ---------------------------------------------------------
# DISCOVER PROJECT ARTIFACTS
# ---------------------------------------------------------

trace_files = discover_files(
    TRACES_DIR,
    ".json"
)

log_files = discover_files(
    LOGS_DIR,
    ".txt"
)

quarantine_exists = QUARANTINE_FILE.exists()

quarantine_records = (
    load_jsonl(QUARANTINE_FILE)
    if quarantine_exists
    else []
)


# ---------------------------------------------------------
# TOP METRICS
# ---------------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "JSON Traces",
    len(trace_files)
)

col2.metric(
    "Evidence Logs",
    len(log_files)
)

valid_quarantine = [
    record
    for record in quarantine_records
    if isinstance(record, dict)
    and "_parse_error" not in record
    and "_read_error" not in record
]

col3.metric(
    "Quarantine Records",
    len(valid_quarantine)
)

col4.metric(
    "Recorded Passing Tests",
    "71",
    help="Result from the completed pytest run."
)


# ---------------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------------

if not trace_files and not log_files:

    st.warning(
        "No trace or log files were found. "
        "Check that traces/ and evidence/logs/ "
        "exist in the project root."
    )


# ---------------------------------------------------------
# DASHBOARD TABS
# ---------------------------------------------------------

overview_tab, traces_tab, logs_tab, quarantine_tab, guide_tab = (
    st.tabs([
        "Overview",
        "JSON Traces",
        "Evidence Logs",
        "Quarantine",
        "Instructions"
    ])
)


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with overview_tab:

    st.subheader("Assessment Tasks")

    task_rows = [

        (
            "Task 1",
            "Message Construction",
            "task1_message_construction"
        ),

        (
            "Task 2",
            "Parameter Sweep",
            "task2_parameter_sweep"
        ),

        (
            "Task 3",
            "Resilience",
            "task3_resilience"
        ),

        (
            "Task 4",
            "Usage Accounting",
            "task4_usage_accounting"
        ),

        (
            "Task 5",
            "Provider Portability",
            "task5_provider_portability"
        ),

        (
            "Stretch",
            "Rate Limiter",
            "task6_rate_limiter"
        ),

        (
            "Guardrails",
            "Guardrail Policies",
            "task7_guardrails"
        ),

        (
            "Task 8",
            "Guarded Multi-Provider Execution",
            "task8_guarded_execution"
        )
    ]

    available_names = {
        path.stem
        for path in trace_files
    }

    for code, title, stem in task_rows:

        found = stem in available_names

        left, right = st.columns([4, 1])

        left.write(
            f"**{code} — {title}**"
        )

        right.write(
            "Available" if found else "No JSON trace"
        )

    st.divider()

    st.subheader("Saved Trace Summaries")

    if trace_files:

        for path in trace_files:

            data = load_json(path)

            summary = summarize_trace(data)

            with st.expander(
                path.name,
                expanded=(
                    path.stem
                    == "task8_guarded_execution"
                )
            ):

                if summary:

                    st.json(
                        summary,
                        expanded=True
                    )

                else:

                    st.info(
                        "No common summary fields detected. "
                        "Use the JSON Traces tab to inspect "
                        "the full record."
                    )

    else:

        st.info(
            "No JSON traces found."
        )

    st.caption(
        "The test result shown above is the recorded "
        "terminal result. This dashboard does not "
        "execute pytest."
    )


# =========================================================
# TAB 2: JSON TRACE VIEWER
# =========================================================

with traces_tab:

    st.subheader("Inspect JSON Traces")

    if trace_files:

        selected_trace = st.selectbox(
            "Select a JSON trace",
            trace_files,
            format_func=lambda path: path.name
        )

        trace_data = load_json(
            selected_trace
        )

        st.caption(
            str(
                selected_trace.relative_to(
                    PROJECT_ROOT
                )
            )
        )

        st.json(
            trace_data,
            expanded=True
        )

        raw_json = json.dumps(
            trace_data,
            ensure_ascii=False,
            indent=2
        )

        st.download_button(
            label="Download Selected Trace",
            data=raw_json,
            file_name=selected_trace.name,
            mime="application/json"
        )

    else:

        st.info(
            "No JSON trace files found."
        )


# =========================================================
# TAB 3: EVIDENCE LOG VIEWER
# =========================================================

with logs_tab:

    st.subheader("Inspect Evidence Logs")

    if log_files:

        selected_log = st.selectbox(
            "Select an evidence log",
            log_files,
            format_func=lambda path: path.name,
            key="selected_log"
        )

        try:

            log_text = selected_log.read_text(
                encoding="utf-8-sig"
            )

        except OSError as exc:

            log_text = (
                f"Could not read log: {exc}"
            )

        st.caption(
            str(
                selected_log.relative_to(
                    PROJECT_ROOT
                )
            )
        )

        st.text_area(
            "Log Contents",
            value=log_text,
            height=480
        )

        st.download_button(
            label="Download Selected Log",
            data=log_text,
            file_name=selected_log.name,
            mime="text/plain"
        )

    else:

        st.info(
            "No evidence logs found in evidence/logs/."
        )


# =========================================================
# TAB 4: FAILURE QUARANTINE
# =========================================================

with quarantine_tab:

    st.subheader("Failure Quarantine Records")

    if quarantine_exists:

        st.caption(
            str(
                QUARANTINE_FILE.relative_to(
                    PROJECT_ROOT
                )
            )
        )

        if quarantine_records:

            st.write(
                f"Loaded {len(quarantine_records)} records."
            )

            st.json(
                quarantine_records,
                expanded=True
            )

            raw_quarantine = QUARANTINE_FILE.read_text(
                encoding="utf-8-sig"
            )

            st.download_button(
                label="Download Quarantine JSONL",
                data=raw_quarantine,
                file_name="quarantine.jsonl",
                mime="application/x-ndjson"
            )

        else:

            st.info(
                "The quarantine file exists "
                "but contains no records."
            )

    else:

        st.info(
            "No quarantine file found. "
            "Expected location: "
            "evidence/outputs/quarantine.jsonl"
        )


# =========================================================
# TAB 5: INSTRUCTIONS
# =========================================================

with guide_tab:

    st.subheader("Run the Dashboard")

    st.markdown(
        """
        Open Windows Command Prompt in the project root.

        Activate the virtual environment:

        ```cmd
        .venv\\Scripts\\activate
        ```

        Start Streamlit:

        ```cmd
        streamlit run dashboard\\app.py
        ```

        Stop the dashboard using `Ctrl+C` in the terminal.

        ### Data and Privacy

        - Reads local JSON traces.
        - Reads local evidence text files.
        - Reads the JSONL quarantine file.
        - Does not load `.env`.
        - Does not display API keys.
        - Does not call OpenAI or Gemini.
        - Does not modify assessment evidence.
        """
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    f"Project root: {PROJECT_ROOT}"
)

st.caption(
    "Chat Models Assessment | Streamlit Dashboard"
)
