# TalentScout

**Evidence-backed hiring intelligence, powered by agentic research.**

TalentScout is a LangGraph-based research agent that answers a practical
recruiting question — *what does the current market look like for the role I
am hiring?* — from live job advertisements. It clarifies ambiguous requests
with the user, retrieves real postings from the Adzuna Jobs API, assesses
each posting's relevance with evidence-grounded structured inference,
extracts and verifies skill requirements, computes deterministic demand,
compensation and skills analytics, and produces a verified hiring brief in
JSON and Markdown.

Every analytical claim in the final report is traceable to specific,
verbatim-quoted posting evidence. Claims that cannot be verified are not
published: reporting fails safely instead.

## Problem statement

Recruiters making sourcing decisions rely on fragmented, anecdotal market
signals. Generic LLM output makes the problem worse: plausible-sounding
claims with no verifiable source. TalentScout treats the hiring market as a
research subject — with structured evidence, bounded inference, explicit
confidence and honest handling of incomplete data — rather than as a prompt
to be improvised.

## Core capabilities

- **Native human-in-the-loop clarification.** Ambiguous hiring requests
  pause the graph via a LangGraph interrupt; the user answers structured
  clarification questions and execution resumes in the same thread.
- **Real retrieval.** Autonomous, tool-bound Adzuna searches with query
  planning, normalization, deduplication and bounded search broadening.
- **Evidence-grounded relevance assessment.** Each classification must cite
  verbatim posting evidence; unsupported evidence is rejected by
  deterministic verification.
- **Skill extraction with evidence verification.** Extracted skill mentions
  are verified against posting text; unverified mentions never reach
  analytics.
- **Deterministic analytics.** Demand, compensation, skill frequency,
  confidence and hiring-outlook computations run in plain Python over the
  verified cohort — never in the LLM.
- **Verified hiring brief.** Structured LLM synthesis with a deterministic
  fallback; the assembled brief is re-verified against the trusted evidence
  catalog before it is exported.
- **Honest execution status.** Complete, limited and failed executions are
  distinguished and propagated to the UI, manifest and exports; partial
  research is always labelled.
- **Model-aware admission control.** Bounded retries, adaptive batching,
  token reservations with conservative reconciliation, and per-model
  controller sharing over one conservative rate limiter.

## End-to-end research workflow

```mermaid
flowchart TD
    A["Hiring request"] --> B["Intake assessment"]
    B -->|"ambiguous"| C["Clarification interrupt (HITL)"]
    C -->|"user answers"| B
    B -->|"unresolvable"| Z1["End: request unresolved"]
    B -->|"clear"| D["Search plan"]
    D --> E["Initialize retrieval"]
    E --> F["Adzuna job search (tool calls)"]
    F --> G["Normalize and deduplicate"]
    G --> H["Relevance assessment (Qwen)"]
    H --> I["Coverage assessment"]
    I -->|"insufficient"| J["Bounded broadening"]
    J --> F
    I -->|"sufficient"| K["Cohort finalization"]
    K --> L["Deterministic demand + compensation analytics"]
    L --> M["Skill extraction (GPT-OSS 20B)"]
    M --> N["Market intelligence"]
    N --> O["Structured synthesis (GPT-OSS 120B)"]
    O --> P["Evidence verification"]
    P -->|"mismatch"| Q["Deterministic fallback / safe failure"]
    P -->|"verified"| R["Brief export: JSON + Markdown + artifacts"]
```

## Technology stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (typed state, conditional routing, native interrupts) |
| Inference | LangChain + langchain-groq (native JSON-schema structured output) |
| Provider | Groq (openai/gpt-oss-120b, qwen/qwen3.8-27b, openai/gpt-oss-20b) |
| Retrieval | Adzuna Jobs API via LangChain tool binding |
| Analytics | NumPy, Pydantic v2 (deterministic, evidence-backed) |
| Frontend | Streamlit (worker/controller lifecycle, live event streaming) |
| Persistence | Atomic JSON artifact writes, SQLite checkpointer path, durable assessment checkpoints |
| Tooling | uv, pytest, ruff |

## Hybrid model allocation

Each analytical task runs on its own resolved model. Unset optional settings
inherit deterministically — skills follow `RELEVANCE_MODEL`, synthesis
follows `GROQ_MODEL`; synthesis never inherits the relevance model.

| Task | Setting | Accepted production allocation |
| --- | --- | --- |
| Orchestration, clarification, planning | `GROQ_MODEL` | `openai/gpt-oss-120b` |
| Relevance assessment | `RELEVANCE_MODEL` | `qwen/qwen3.8-27b` |
| Skill extraction | `SKILL_MODEL` | `openai/gpt-oss-20b` |
| Report synthesis | `SYNTHESIS_MODEL` | `openai/gpt-oss-120b` |

Model identity is part of every durable assessment cache fingerprint, so a
model change can never silently restore incompatible assessments. Separate
model identifiers do **not** guarantee independent provider quotas: all
models share one conservative rate limiter, and provider-reported cooldowns
block every task regardless of model scope. There is no automatic model
fallback. See [docs/configuration_profiles.md](docs/configuration_profiles.md)
and [docs/architecture.md](docs/architecture.md).

## Installation and prerequisites

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/) for dependency management
- A Groq API key (required)
- An Adzuna Jobs API app ID and key (required for retrieval; intake-only
  runs do not need them)

### Windows (CMD)

```bat
git clone <repository-url>
cd TalentScout
uv sync
copy .env.example .env
:: edit .env and fill in GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
uv run streamlit run app.py
```

### Linux / macOS

```bash
git clone <repository-url>
cd TalentScout
uv sync
cp .env.example .env
# edit .env and fill in GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
uv run streamlit run app.py
```

## Environment configuration

Copy `.env.example` to `.env` and provide at minimum:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Groq credential (never logged, never exported) |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Adzuna Jobs API credentials |
| `GROQ_MODEL` | Orchestration model (required, non-empty) |
| `RELEVANCE_MODEL` / `SKILL_MODEL` / `SYNTHESIS_MODEL` | Optional task-specific overrides |
| `SEARCH_TARGET_POSTINGS` / `SEARCH_MIN_POSTINGS` / `SEARCH_MAX_POSTINGS` | Retrieval volume targets |
| `RELEVANCE_TOKENS_PER_MINUTE` / `RELEVANCE_REQUESTS_PER_MINUTE` / `RELEVANCE_MAX_WAIT_SECONDS` | Provider quota policy and bounded waiting |
| `MAX_CLARIFICATION_ROUNDS` | HITL clarification budget |
| `CHECKPOINT_DB_PATH` | Checkpointer database path |

The full annotated list lives in `.env.example`. Never commit the real
`.env`. See [docs/usage.md](docs/usage.md) for field-by-field guidance and
[docs/configuration_profiles.md](docs/configuration_profiles.md) for tested
research profiles.

## Streamlit launch

```bash
uv run streamlit run app.py
```

The frontend runs the production graph in a background worker, streams stage
progress, presents clarification questions when the graph interrupts, and
reports complete, limited and failed executions distinctly. Verified reports
render a natural-language executive summary; machine-readable JSON and
Markdown downloads are always available.

## CLI usage

```bash
# Full pipeline (interactive clarification in the terminal)
uv run talentscout "Data Analyst in London, United Kingdom"

# Phase 1 only: intake assessment and clarification (no retrieval credentials needed)
uv run talentscout --plan-only "Data Analyst in London"

# Retrieval without market intelligence
uv run talentscout --retrieval-only "Data Analyst in London"

# Retrieval and analytics without brief synthesis
uv run talentscout --analytics-only "Data Analyst in London"

# Resume interrupted assessment work under the original thread ID
uv run talentscout --resume <original_thread_id>
```

With no request argument, the CLI prompts for one. Supported diagnostic
utilities (all default to offline dry-run behaviour; live inference requires
an explicit `--live` flag):

```bash
uv run python scripts/check_environment.py
uv run python scripts/benchmark_inference.py --thread-id <uuid> --dry-run
uv run python scripts/evaluate_candidate_model.py --stage compatibility --thread-id <uuid> --dry-run
```

## Research configuration profiles

Three validated starting profiles (quick demonstration, standard research,
large-volume research) plus the hybrid model profile are documented in
[docs/configuration_profiles.md](docs/configuration_profiles.md), including
the batch/arithmetic that determines whether a workload can realistically
complete under a given provider quota.

## Evidence verification and analytical methodology

1. **Evidence grounding.** Relevance decisions and skill mentions must quote
   posting text verbatim (normalized matching). Unsupported quotations are
   rejected and the affected constraint is downgraded, never guessed.
2. **Cohort separation.** Postings are split into exact-match and
   occupational cohorts; analytics and denominators are reported per cohort.
3. **Deterministic analytics.** Demand counts, employer distribution,
   salary normalization and skill frequencies are computed in Python with
   explicit supporting-posting counts and denominators.
4. **Confidence and outlook.** Heuristic policies over verified evidence
   produce confidence labels and a three-class hiring outlook
   (favourable / competitive / hard to fill), always with their limitations.
5. **Brief verification.** The assembled brief is re-verified field by field
   against the trusted evidence catalog — narrative claims, recommendations,
   hiring outlook and supporting counts. A verified deterministic fallback
   remains available when model synthesis is unavailable or fails
   verification; unverified briefs are never exported as verified.

## Failure handling and recovery

- Every node executes under guarded execution: provider exceptions become
  sanitized, human-readable failures; no stack traces or credentials reach
  the user.
- Provider rate limits produce bounded waiting with Retry-After handling;
  when a cooldown exceeds the configured waiting allowance, processing
  stops and the execution is reported as limited — never silently retried
  past its budget.
- Relevance and skill assessments persist to durable checkpoints after each
  verified batch. `uv run talentscout --resume <thread_id>` restores
  compatible completed assessments and validated retrieval snapshots.
  This is assessment-level recovery, not full graph-state resumption.
- Terminal executions persist available validated artifacts (retrieval,
  analytics, brief) under the actual thread ID, including on failure.

Details: [docs/recovery.md](docs/recovery.md).

## Outputs

Each verified run exports, under `artifacts/<kind>/<thread_id>/`:

| Directory | Contents |
| --- | --- |
| `retrieval/` | Raw/normalized postings, relevance decisions, search plan and attempts, retrieval statistics |
| `analytics/` | Demand, compensation, skills analytics, confidence, hiring outlook, skill assessments, inference statistics |
| `briefs/` | `hiring_brief.json`, `hiring_brief.md`, evidence catalog, verification report, synthesis statistics, integrity manifest |

Manifests record execution status, verification status, synthesis method and
the effective model allocation. All writes are atomic. Artifact directories
are git-excluded.

## Repository structure

```
TalentScout/
├── app.py                  # Streamlit application entry point
├── src/talent_scout/
│   ├── cli.py              # CLI entry point (plan-only / retrieval-only / analytics-only / resume)
│   ├── config.py           # Validated settings from environment
│   ├── graph/              # LangGraph builder, nodes, routing, typed state, checkpointer
│   ├── processing/         # Inference control, batching, caching, recovery, normalization
│   ├── analytics/          # Deterministic demand / compensation / skills / outlook analytics
│   ├── evidence/           # Evidence catalog and verification
│   ├── reporting/          # Brief assembly, verification, synthesis, Markdown, export
│   ├── prompts/            # Structured inference prompts
│   ├── providers/          # Groq and Adzuna provider implementations
│   ├── schemas/            # Pydantic domain schemas
│   ├── tools/              # LangChain job-search tool binding
│   └── ui/                 # Streamlit worker, controller, adapters, components
├── tests/                  # Unit and integration suites (807 tests)
├── scripts/                # Diagnostics, benchmarks, candidate-model evaluation
├── docs/                   # Architecture, usage, recovery, profiles, evidence
└── examples/               # Genuine verified sample research outputs
    ├── 01-clear-request/   # "Data Analyst in Bangalore" — no clarification needed
    ├── 02-ambiguous-request/ # HITL clarification exercised (3 rounds, 3 questions)
    └── benchmark/          # Supplementary frozen-dataset benchmark summary
```

## Testing and validation

```bash
uv run pytest -q
uv run python -m compileall -q src tests scripts app.py
uv run ruff check src tests scripts app.py
uv run ruff format --check src tests scripts app.py
```

The regression suite (807 tests) covers configuration resolution, quota
accounting, cache isolation, graph integration with provider doubles,
evidence verification, presentation logic, artifact persistence and
recovery. No test performs live provider calls.

## Measured benchmark results

A frozen 20-posting historical research dataset was used to compare the
accepted hybrid allocation against the historical single-model baseline.
All figures were reconciled against individual invocation logs.

| Metric | Historical baseline | Hybrid benchmark | Change |
| --- | --- | --- | --- |
| Actual inference tokens (total) | 32,495 | 20,103 | −38.1% |
| Relevance tokens | 23,773 | 12,950 | −45.5% |
| Relevance completion | 20/20 | 20/20 | — |
| Skill assessment completion | — | 4/4 | — |
| HTTP requests | — | 11 | — |
| Rate-limit events | — | 0 | — |
| Hiring brief | verified | verified, complete execution, LLM-verified synthesis | — |

The comparison is not a controlled model-only experiment: inference
infrastructure changed between runs and the confirmed relevant cohort
differed (12 classification disagreements were adjudicated in the final
evidence audit). No claim of universal classification accuracy improvement
or statistically significant performance gain is made. Details:
[docs/benchmarks.md](docs/benchmarks.md).

A recent live software-engineer research run (London) completed 15/15
relevance assessments and 5/5 skill assessments with a verified brief and
zero verified skill mentions — the provider returned truncated teaser
descriptions with no explicit competency text, which evidence verification
correctly treated as insufficient. Details:
[docs/benchmarks.md](docs/benchmarks.md#latest-live-validation).

## Known limitations

Job advertisements measure observed hiring activity, not candidate supply.
Provider descriptions may be truncated, and salary disclosure is often
sparse — a single observed salary is not a market range. Confidence and
outlook are heuristic policies over small samples. Evidence matching is
verbatim, not a guarantee of semantic correctness. Qwen's strict occupation
matching may exclude adjacent legitimate roles, and the hybrid benchmark
recorded 12 classification disagreements against its historical reference.
Intake, planning and retrieval agent turns bypass the shared analytical
admission controller. Large datasets have offline coverage only.
Cross-process recovery is assessment recovery, not graph-state resumption.
Per-assessment model identity is not individually persisted, and historical
artifacts may predate subsequent fixes. The full list:
[docs/usage.md](docs/usage.md#known-limitations) and
[docs/benchmarks.md](docs/benchmarks.md#known-limitations).

## Documentation navigation

- [Architecture](docs/architecture.md) — graph orchestration, HITL flow, admission control, recovery boundaries
- [Usage](docs/usage.md) — configuration, running research, interpreting findings
- [Troubleshooting](docs/troubleshooting.md) — quota limits, failures, status meanings
- [Configuration profiles](docs/configuration_profiles.md) — tested research and model profiles
- [Recovery](docs/recovery.md) — what is recoverable, fingerprints, budgets
- [Benchmarks and live validation](docs/benchmarks.md) — measured evidence
- [Assessment coverage map](docs/assessment_coverage.md) — capability vs. proof
- [Examples](examples/README.md) — two genuine verified research outputs: a clear request and an ambiguous request with native clarification, plus supplementary benchmark evidence
