# Architecture

TalentScout is a LangGraph-based research agent. A typed state graph
orchestrates clarification, retrieval, relevance assessment, skill
extraction, deterministic analytics and verified reporting. Every analytical
node receives its resolved model through dependency injection at graph
construction time, and every node runs under guarded execution so provider
failures become sanitized, human-readable errors.

## Typed LangGraph state

`graph/state.py` defines `ScoutState` as a `TypedDict` with `total=False`
covering four phases:

- **Phase 1 — intake:** `raw_request`, `hiring_request`, clarification
  questions/history/round count, `assumptions`, `search_plan`, `errors`,
  `status`.
- **Phase 2 — retrieval:** search control (`search_retry_count`,
  `active_lookback_days`, `tool_calls_used`), serialized postings
  (`raw_postings`, `relevant_postings`, `occupational_postings`),
  `relevance_decisions`, cohort statistics, per-round relevance checkpoint
  identity (`relevance_round`) and inference statistics.
- **Phase 3 — intelligence:** `market_analytics`, `skill_assessments`,
  `skill_inference_statistics`, `market_intelligence`, `analytics_status`.
- **Phase 4 — reporting:** `hiring_brief`, `evidence_catalog`,
  `brief_selection`, `synthesis_statistics`, `brief_verification`,
  `brief_status`, `execution_status`, `model_allocation`,
  `stage_timings`.

State stays JSON-serializable; no live clients are stored in state. Fields
used across node boundaries are declared explicitly — LangGraph drops
undeclared keys from node updates, which previously lost
`execution_status` and `model_allocation` before they reached the worker
and artifact manifests.

## Graph orchestration

### Nodes and conditional transitions

```mermaid
flowchart TD
    S(["START"]) --> A["assess<br/>intake assessment"]
    A -->|"clarify"| C["clarify<br/>native interrupt (HITL)"]
    A -->|"plan"| P["plan<br/>search planning"]
    A -->|"unresolved"| U["unresolved"]
    C -->|"answered"| A
    C -->|"max rounds"| U
    U --> E(["END"])
    P -->|"continue"| IR["initialize_retrieval"]
    P -->|"end"| E
    IR --> RJ["retrieve_jobs<br/>Adzuna tool calls"]
    RJ -->|"continue"| FR["filter_relevance<br/>relevance assessment"]
    RJ -->|"end"| E
    FR -->|"continue"| AC["assess_coverage"]
    FR -->|"end"| E
    AC -->|"broaden"| BS["broaden_search<br/>bounded broadening"]
    AC -->|"finalize"| FI["finalize_retrieval"]
    AC -->|"end"| E
    BS -->|"continue"| RJ
    BS -->|"end"| E
    FI -->|"continue (analytics enabled)"| AM["analyze_market<br/>deterministic analytics"]
    FI -->|"analytics disabled"| E
    AM -->|"continue"| ES["extract_skills<br/>evidence-verified extraction"]
    AM -->|"end"| E
    ES -->|"continue"| FN["finalize_intelligence<br/>market intelligence"]
    ES -->|"end"| E
    FN -->|"continue (brief enabled)"| GB["generate_hiring_brief<br/>synthesis + verification"]
    FN -->|"brief disabled"| E
    GB --> E
```

Non-interrupting nodes are wrapped in `guarded_execution` (sanitized error
capture) and `timed_execution` (monotonic stage wall-clock timings merged
across updates). The `clarify` node is deliberately **not** guarded: a
native LangGraph interrupt must propagate to the runtime.

The builder supports staged compilation: `--plan-only`,
`--retrieval-only` and `--analytics-only` drop later phases and their
edges, so planning-only execution needs no retrieval credentials and never
instantiates unused models.

### Native human-in-the-loop clarification

`graph/nodes/clarification.py` raises a native LangGraph `interrupt()`
carrying the round number and structured questions. The CLI and the
Streamlit worker resume with `Command(resume=...)` in the same thread; the
node restarts and `interrupt()` returns the supplied human response.
Routing (`after_assessment`, `after_clarification`) bounds clarification by
`MAX_CLARIFICATION_ROUNDS`; an unresolvable request terminates as
`unresolved` rather than fabricating constraints.

```mermaid
sequenceDiagram
    participant U as User (CLI / Streamlit)
    participant G as LangGraph runtime
    participant N as clarify node
    U->>G: invoke(request)
    G->>N: assess -> clarify
    N-->>G: interrupt(questions, round)
    G-->>U: __interrupt__ payload
    U->>G: Command(resume=answers)
    G->>N: node restarts; interrupt() returns answers
    N->>G: clarification_history updated
    G->>N: re-route assess (clear / clarify again / unresolved)
```

Search planning (`plan`) turns the validated `HiringRequest` into a
`SearchPlan`; the retrieval node binds LangChain job-search tools (Adzuna)
to the orchestration model with bounded tool calls.

## Retrieval, cohorts and broadening

`initialize_retrieval` → `retrieve_jobs` executes tool-bound Adzuna
searches with bounded retries. Results pass normalization (HTML
unescaping, tag stripping, whitespace collapse, safe-URL validation) and
deduplication before relevance assessment. `filter_relevance` runs
evidence-grounded structured inference over adaptive batches, then cohorts
are split (`processing/cohorts.py`) into exact-match and occupational
sets. `assess_coverage` compares cohort sufficiency against
`SEARCH_MIN_POSTINGS`; `broaden_search` widens the query and window under
a bounded attempt budget that preserves the global inference budget.
Broadening changes the posting collection, so relevance checkpoints use a
per-round identity (`relevance/round_NNN.json`) to preserve unrelated
completed assessments.

## Deterministic analytics

`analyze_market` computes demand, compensation and skill analytics in plain
Python (`analytics/demand.py`, `compensation.py`,
`salary_normalization.py`, `skill_aggregation.py`) over the verified
cohorts, with explicit supporting-posting counts, denominators and
per-cohort limitations. Salary provenance (disclosed / predicted / unknown)
is tracked separately; a single observation is reported as an observation,
never a market range. `finalize_intelligence` assembles
`MarketIntelligence` with confidence labels, the three-class hiring
outlook, global skill-coverage verification and the aggregate limitation
list.

## Evidence catalog, verification and synthesis

`generate_hiring_brief` runs a three-stage pipeline:

1. **Evidence catalog** (`evidence/catalog.py`): validated analytical
   values with verbatim posting evidence and posting IDs.
2. **Structured synthesis** (`reporting/synthesis.py`): the synthesis model
   produces a narrative and recommendations grounded in the catalog. A
   deterministic fallback composes the same narrative from trusted values
   when the model call fails or is unavailable. A successful provider
   request is distinguished from successful model synthesis in
   `synthesis_statistics` (`fallback_used`).
3. **Verification** (`reporting/verification.py`): the assembled brief is
   re-verified field by field against the catalog — narrative claims,
   recommendation support, hiring outlook (canonical
   `model_dump(mode="json")` comparison with field-level difference
   reporting) and supporting counts. Verification failure raises
   `EvidenceVerificationError`; the node fails safely rather than exporting
   an unverified brief.

**Execution status versus verification status.** `brief_status`
(`verified`) records that the brief passed evidence verification.
`execution_status` (`complete` / `limited` / `failed`) records whether
research itself finished — assessment counts, provider degradation, and
coverage. A verified brief from partial research is still reported as
limited; neither field is inferred from the other. Both are declared in
`ScoutState`, propagated through the worker's terminal state, the
controller, session state, the presentation adapter and the artifact
manifest.

## Task-specific model allocation

`providers/llm.py` exposes `create_llm`, `create_relevance_llm`,
`create_skill_llm` and `create_synthesis_llm` over one ChatGroq
construction path with native JSON-schema structured output. Resolution
(`config.py`):

| Task | Setting | Inherits when unset |
| --- | --- | --- |
| Orchestration, clarification, planning | `GROQ_MODEL` | required |
| Relevance assessment | `RELEVANCE_MODEL` | `GROQ_MODEL` |
| Skill extraction | `SKILL_MODEL` | resolved relevance model |
| Report synthesis | `SYNTHESIS_MODEL` | `GROQ_MODEL` (never the relevance model) |

Resolved values must be non-empty; invalid configuration is rejected at
startup. The effective allocation is injected into graph nodes and recorded
in state as `model_allocation`, which flows into execution metadata and
artifact manifests. No node infers another task's model at runtime and
there is no automatic fallback between models.

## Model-aware admission control

`ModelControllerRegistry` (`processing/inference_controller.py`) maps each
resolved `(provider, model)` pair to its own `InferenceController` so
task-level telemetry, reconciliation state and rate-limit attribution stay
scoped to the model that actually served the requests. All controllers
share **one conservative rate limiter** (`processing/rate_limiter.py`):
Groq rate limits apply per organization and cannot be safely partitioned by
model identifier, so a cooldown registered by any model blocks every task
regardless of scope. Requests reserve tokens before invocation
(reserve-then-persist); actual usage is reconciled conservatively
(`INFERENCE_RECONCILIATION_MODE=conservative`) so an admitted reservation
is never reduced. Known limitation: intake, planning and retrieval agent
turns invoke the orchestration model outside the shared analytical
admission controller (documented in
[docs/usage.md](usage.md#known-limitations)).

## Model-specific cache fingerprints

Durable relevance and skill checkpoints
(`artifacts/checkpoints/<thread_id>/`) fingerprint the task, assessment
policy version, **actual resolved model identity**, prompt, response and
assessment schemas, hiring constraints and posting content. A fingerprint
mismatch raises `CheckpointMismatchError`: the checkpoint file is left
untouched, a warning is recorded, and the affected work is re-executed
under the new model. Completed assessments from tasks whose model did not
change are preserved. Historical artifacts are never reinterpreted under a
new model identity.

## Streamlit worker and controller lifecycle

`app.py` starts `ui/app_session.py` + `ui/worker.py` + `ui/controller.py`:

- `ResearchWorker` runs the compiled graph on a background thread, streams
  stage events and metric updates from real state updates, collects
  clarification answers, and supports cancellation after the current node
  completes.
- `_emit_terminal` extracts a whitelisted terminal state (including
  `skill_assessments`, `execution_status`, `model_allocation`) and hands it
  to the controller.
- `WorkspaceController` finalizes session state (execution status, adapted
  report view model) and exports the artifact trio — brief, retrieval and
  analytics — under the actual thread ID. Export failures are recorded and
  surfaced; they never invalidate a verified in-memory report and are
  never swallowed silently.
- `ui/adapters.py` and `ui/view_models.py` build the recruiter-facing view
  model from validated values only; presentation never mutates analytical
  values and adds no LLM calls.

## Terminal artifact export

`analytics/export.py`, `retrieval export` and `reporting/export.py` write
atomic JSON under `artifacts/{retrieval,analytics,briefs}/<thread_id>/`.
Brief manifests record verification status, execution status, synthesis
method, effective model allocation and per-file SHA-256 hashes. Failed
executions preserve their available validated research artifacts. All
artifact directories are git-excluded.

## Recovery boundaries

- **Same-process HITL resumption:** native; the in-memory checkpointer
  supports `Command(resume=...)` continuation within the running process.
- **Cross-process durability:** assessment-level only — durable relevance
  and skill checkpoints plus validated retrieval snapshots let a new graph
  instance reuse every completed provider assessment. This is **not**
  equivalent to persistent LangGraph checkpoint resumption; interrupted
  graph execution does not resume from the interrupted node in a new
  process. Full graph-state resumption would require a persistent
  checkpointer (for example `langgraph-checkpoint-sqlite`), which is
  deliberately not introduced. Invocation accounting is preserved across
  interrupted runs so a restart can never grant a fresh call budget.

Details and operational guarantees: [docs/recovery.md](recovery.md).
