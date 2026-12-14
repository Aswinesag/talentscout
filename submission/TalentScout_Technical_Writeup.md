# TalentScout — Evidence-Backed Hiring Intelligence

*Agentic, evidence-verified hiring market research with task-specialized LLMs.*

## Problem and approach

Recruiters need defensible answers to a practical question: what does the market look like for the role I am hiring? Search results return anecdotes. TalentScout is a LangGraph-based research agent that clarifies the hiring request with the user, retrieves real postings from the Adzuna Jobs API, assesses each posting's relevance with structured inference, and produces a hiring brief whose quantitative claims are anchored to verbatim posting quotations. The design principle is evidence-first: claims that cannot be verified against retained source evidence are rejected, not softened.

## Architecture

A typed LangGraph state machine routes between nodes with conditional edges: intake → clarification → planning → retrieval → relevance assessment → analytics → skill extraction → synthesis. Ambiguous requests pause the graph through a native LangGraph interrupt; the user's answers resume execution in the same thread via `Command`-based resumption under a bounded clarification budget. Retrieval is autonomous, tool-bound Adzuna search (LangChain tool binding) with normalization, deduplication and bounded search broadening when results are sparse.

## Hybrid model specialization

Inference is task-specialized across four Groq-hosted models, each resolved from explicit configuration with documented inheritance: orchestration and planning `openai/gpt-oss-120b`; relevance assessment `qwen/qwen3.8-27b`; skill extraction `openai/gpt-oss-20b`; report synthesis `openai/gpt-oss-120b`. Model-aware admission control shares rate-limit budgets across tasks that use the same model and quota scope, applies provider cooldowns to the correct scope, and records task-level and model-level telemetry without double counting.

## Structured outputs and deterministic analytics

Relevance and skill inference use Pydantic-schema-constrained outputs with mandatory constraint decisions (occupation, geography, active vacancy). Demand, compensation and skill-frequency analytics are deterministic computations over assessed postings, with explicit denominators and disclosed salary limitations.

## Evidence-constrained synthesis and verification

A synthesis model drafts the narrative brief, with a deterministic fallback for provider failure. The assembled brief is re-verified against the trusted evidence catalog — narrative claims, recommendations, hiring outlook and skill frequencies — before a verified status is granted. Execution status and report verification status are tracked independently, so a partially executed run is never presented as a verified result.

## Failure handling and recovery

Inference uses bounded retries, adaptive batch splitting for oversized or failed requests, Retry-After-aware waiting and conservative token reconciliation. Assessment-cache fingerprints include the resolved model identity, so a model change cannot silently restore incompatible results; cross-process recovery restores completed assessments, which is distinct from full graph-state resumption.

## Measured results

| Metric | Historical baseline | Hybrid allocation |
| --- | --- | --- |
| Relevance completion (frozen 20-posting dataset) | 20/20 | 20/20 |
| Skill assessment completion | — | 4/4 |
| Actual inference tokens | 32,495 | 20,103 (−38.1%) |
| HTTP provider requests | — | 11 |
| Rate-limit events | 0 | 0 |

The comparison is not a controlled model-only experiment: inference infrastructure and the confirmed relevant cohort also changed, so no universal classification-accuracy or speed claim is made. A fresh live run (software engineer, London) completed 15/15 relevance assessments, confirmed 5 matching postings across 3 employers, exercised native clarification (3 rounds, 3 questions) and produced a verified brief with LLM-verified synthesis — including an honest zero-verified-skills outcome where provider-truncated descriptions contained no explicit competencies. Two genuine curated end-to-end samples accompany the repository.

## Limitations and future work

Posting analytics measure observed hiring activity, not candidate supply; provider descriptions may be truncated; salary disclosure is sparse and one observation is not a range; confidence and outlook are heuristic policies; evidence matching establishes grounding, not semantic truth; Qwen's strict occupation matching may exclude adjacent legitimate roles; intake, planning and retrieval agent turns bypass the shared analytical admission controller; per-assessment model identity is not individually persisted. Future work: persistent graph checkpointing, richer salary imputation and broader live-scale validation.

*807 automated tests · Python 3.12 · LangGraph · LangChain · Pydantic v2 · Streamlit · Groq (GPT-OSS, Qwen 3.8)*
