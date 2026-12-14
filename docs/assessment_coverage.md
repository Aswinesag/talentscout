# Assessment coverage map

This document maps the assessment requirements to their
implementation modules, automated tests, live validation
evidence and known limitations. Status labels:

- **Implemented** — production code exists.
- **Tested** — covered by the automated suite (807 tests).
- **Live validated** — exercised against real Adzuna/Groq
  providers in the Phase 5.2 frozen benchmark and earlier live
  runs.
- **Unverified** — implemented but not yet exercised live.

The mapping distinguishes capability from proof: an item can be
implemented and tested while its behaviour at live scale is
still unverified.

## LangGraph and execution architecture

| Requirement | Implementation | Tests | Live | Limitations |
|---|---|---|---|---|
| Typed LangGraph state | `graph/state.py` (Pydantic models) | `tests/unit/test_graph_state.py` | Yes | State stays JSON-serializable; no live clients stored |
| Native interrupts + resume | `graph/builder.py`, clarification node | `tests/unit/test_clarification_flow.py` | Yes | Cross-process resumption not claimed; in-memory checkpointer only |
| Conditional routing | `graph/builder.py` edges | `tests/unit/test_graph_routing.py` | Yes | — |
| LangChain tools | `tools/jobs.py` (Adzuna) | `tests/unit/test_tools_jobs.py` | Yes | Bounded retries; no URL logging |
| Real job API integration | `providers/adzuna.py` | `tests/integration/` (doubles at boundary) | Yes | No live calls in CI; live evidence from manual runs |
| Clarification (HITL) | `graph/nodes/clarify.py` | `tests/unit/test_clarification_flow.py` | Yes | Same-thread `Command(resume=...)` only |
| Error handling | `processing/failure_policy.py` | `tests/unit/test_semantic_failure_policy.py` | Yes | Unexpected internal errors halt rather than retry |

## Inference pipeline

| Requirement | Implementation | Tests | Live | Limitations |
|---|---|---|---|---|
| Structured model output | `processing/structured_inference.py` | `tests/unit/test_structured_inference.py` | Yes | Raw-response capture on supported models |
| Adaptive batch planning | `processing/inference_batches.py`, `adaptive_batching.py` | `tests/unit/test_adaptive_inference.py` | Yes | Batch-size limits unchanged for benchmark comparability |
| Relevance assessment | `processing/relevance.py` | `tests/unit/test_relevance.py`, `test_adaptive_inference.py` | Yes (20/20 in frozen benchmark) | — |
| Skill extraction | `analytics/skill_extraction.py` | `tests/unit/test_skill_extraction.py` | Yes (4/4 hybrid benchmark; 5/5 latest live run) | Zero verified skills in the latest live run traced to provider-truncated descriptions |
| Synthesis | `reporting/synthesis.py` | `tests/unit/test_synthesis.py` | Yes (LLM-verified synthesis in the hybrid benchmark and latest live run; deterministic fallback verified live earlier) | — |
| Token accounting | `processing/inference_controller.py`, `rate_limiter.py` | `tests/unit/test_token_reconciliation.py`, `test_inference_accounting_integrity.py` | Yes | Telemetry-only defect fixed; admission unaffected |
| Persistent call budget | `processing/inference_budget.py`, `durable_assessments.py` | `tests/unit/test_durable_assessments.py`, `tests/integration/test_recovery_budget_safety.py` | Yes | Single-writer store; no distributed locking |
| Assessment-level recovery | `processing/recovery.py`, `graph/nodes/retrieval.py` | `tests/integration/test_inference_recovery.py` | Yes | Compatible fingerprints only; retrieval changes may force re-execution |

## Search and coverage

| Requirement | Implementation | Tests | Live | Limitations |
|---|---|---|---|---|
| Search planning | `processing/search_planner.py` | `tests/unit/test_search_planner.py` | Yes | — |
| Deduplication | `processing/normalization.py` | `tests/unit/test_normalization.py` | Yes | — |
| Bounded search broadening | `graph/nodes/retrieval.py` | `tests/unit/test_retrieval.py` | Yes | Broadening preserves global call budget |
| Large-volume processing | analytics modules | `tests/integration/test_large_volume_pipeline.py` (201/250/400) | Analytics offline only; live unverified at 400 | Free-tier quotas cannot complete 400-posting runs |
| Coverage verification | `graph/nodes/coverage.py`, `verify_assessment_coverage()` | `tests/unit/test_coverage.py` | Yes | Incomplete coverage reported explicitly, never hidden |

## Intelligence and reporting

| Requirement | Implementation | Tests | Live | Limitations |
|---|---|---|---|---|
| Demand intelligence | `analytics/demand.py`, `reporting/selection.py` | `tests/unit/test_mandatory_demand_evidence.py` | Yes | Mandatory evidence auto-inserted; sample ≠ market stated |
| Compensation intelligence | `analytics/compensation.py`, `salary_normalization.py` | `tests/unit/test_compensation_reporting.py` | Yes | Provider provenance not independently verified (stated); small samples handled explicitly |
| Skill intelligence | `analytics/skill_aggregation.py`, `skill_quality.py` | `tests/unit/test_actionable_skill_recommendations.py` | Yes | Contextual phrases excluded from recommendations; no forced recommendation count |
| Confidence labels | `analytics/confidence.py` | `tests/unit/test_confidence_outlook.py` | Yes | — |
| Supporting posting counts | `evidence/catalog.py`, `reporting/recommendations.py` | `tests/unit/test_skill_support_counts_unique_postings.py` | Yes | Union of referenced posting IDs |
| Hiring recommendations | `reporting/recommendations.py` | `tests/unit/test_reporting.py` | Yes | Hiring-manager validation recommended when evidence is thin |
| Hiring outlook (three-class) | `analytics/outlook.py` | `tests/unit/test_hiring_outlook_policy.py` | Yes | Posting-based proxies, not candidate-supply measurement; stated limitation |
| JSON + Markdown output | `reporting/assembler.py`, `markdown.py` | `tests/unit/test_reporting.py`, `test_markdown.py` | Yes | — |
| Run notes / limitations | `reporting/assembler.py`, `cli.py` | `tests/integration/test_final_backend_acceptance.py` | Yes | Execution status: complete / limited / failed |
| Brief verification | `reporting/verification.py` | `tests/unit/test_brief_evidence.py` | Yes | Fallback briefs remain valid when verified |

## Security

| Requirement | Implementation | Tests | Limitations |
|---|---|---|---|
| No credentials in source/artifacts | `.env.example`, `config.py` | `tests/integration/test_final_backend_acceptance.py` (artifact scan) | Real `.env` never committed |
| URL sanitization | `processing/normalization.py` (`safe_url`) | `tests/unit/test_normalization.py` | http/https only; userinfo rejected |
| Untrusted posting content | prompt boundaries, `safe_text` escaping | `tests/unit/test_markdown.py` | Posting text never interpreted as instructions |
| Thread-ID path validation | `canonical_thread_id` (CLI, benchmark) | `tests/integration/test_benchmark_harness.py` | Canonical UUID required for all thread-scoped paths |
| Bounded HTTP behaviour | `providers/adzuna.py`, `providers/llm.py` | config validation | Timeouts and retry caps validated in config |

## Explicitly unverified capabilities

- Full live inference at 400 postings (analytics tested
  offline only).
- Cross-process LangGraph graph resumption (in-memory
  checkpointer only; assessment-level recovery is the
  supported cross-process mechanism).
- Live provider behaviour under sustained paid-tier TPM.
