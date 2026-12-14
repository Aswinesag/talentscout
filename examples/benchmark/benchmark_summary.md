# Hybrid benchmark — supplementary engineering evidence

> **Status: supplementary engineering evidence, not one of the two
> end-to-end research examples.** This run is an offline replay of a frozen
> 20-posting dataset through live model inference for model-allocation
> evaluation. It is not a fresh retrieval research run.

## Run identity

- Source thread (frozen dataset): `e3dbd28b-036c-4e41-95ed-9d1ed64ffc99`
  (historical live retrieval: "Backend Developer in London", 20 real postings)
- Benchmark execution: 14 December 2026, live Groq inference, no new
  Adzuna requests
- Evaluation artifacts:
  `artifacts/evaluation/qwen_qwen3.8-27b+skill-openai_gpt-oss-20b+synthesis-openai_gpt-oss-120b/benchmark/e3dbd28b-036c-4e41-95ed-9d1ed64ffc99_20261214T081418/`

## Measured results

| Metric | Historical baseline | Hybrid benchmark |
| --- | --- | --- |
| Relevance completion | 20/20 | 20/20 |
| Skill assessment completion | — | 4/4 |
| Actual inference tokens (total) | 32,495 | 20,103 |
| Relevance tokens | 23,773 | 12,950 |
| HTTP provider requests | — | 11 |
| Rate-limit events | 0 | 0 |
| Hiring brief | verified | verified |
| Execution status | — | complete |
| Synthesis method | — | LLM-verified |

Observed reductions: **38.1% total actual tokens**, **45.5% relevance
tokens**.

## Corrected telemetry interpretation

The historical benchmark's original console summary undercounted usage.
Both columns above were reconciled against individual invocation logs
during the final evidence audit; the evaluator's run summary had
under-attributed one relevance batch and the synthesis request. Persisted
per-invocation statistics are the authoritative source. Historical
artifacts were preserved unchanged.

## Comparison caveats

- **Not a controlled model-only experiment.** Inference infrastructure
  changed between runs and the confirmed relevant cohort differed
  (4 relevant in the hybrid run versus 6 historically). Token reductions
  reflect both effects.
- **12 classification disagreements** against the historical reference
  were adjudicated qualitatively (better-supported, historically
  better-supported, both defensible, and insufficient-evidence cases).
  No claim of universal classification accuracy improvement is made.
- Qwen's lower uncertainty rate reflects stricter occupation matching,
  which may exclude adjacent legitimate roles (possible false negatives).
- Token savings are not a proxy for latency or quality improvement; no
  statistically significant performance claim is made.
- The hybrid profile is the accepted production allocation, documented in
  [docs/benchmarks.md](../../docs/benchmarks.md).

## Dataset note

The frozen 20-posting dataset is **not published**: it contains provider
retrieval content whose redistribution rights are unclear. Only aggregate
metrics and this summary are published.
