# Benchmarks and live validation

Measured evidence for TalentScout's accepted model allocation. All figures
were reconciled against individual provider invocation logs during the
final evidence audits; historical artifacts were preserved unchanged.

## Historical baseline

The historical 20-posting benchmark ran on the single-model allocation
(`openai/gpt-oss-20b` for relevance and skills):

| Metric | Value |
| --- | --- |
| Actual inference tokens (total) | 32,495 |
| Relevance tokens | 23,773 |
| Relevance completion | 20/20 |

The historical benchmark's original summary undercounted usage. The figures
above are the reconciled values from the final evidence audit, not the
original console summary.

## Hybrid benchmark (accepted allocation)

The frozen 20-posting dataset was re-evaluated with the hybrid allocation:
Qwen (`qwen/qwen3.8-27b`) for relevance, GPT-OSS 20B for skill extraction,
GPT-OSS 120B for orchestration and synthesis.

| Metric | Historical baseline | Hybrid benchmark | Change |
| --- | --- | --- | --- |
| Actual inference tokens (total) | 32,495 | 20,103 | −38.1% |
| Relevance tokens | 23,773 | 12,950 | −45.5% |
| Relevance completion | 20/20 | 20/20 | — |
| Skill assessment completion | — | 4/4 | — |
| HTTP provider requests | — | 11 | — |
| Rate-limit events | 0 | 0 | — |
| Hiring brief | verified | verified | — |
| Execution status | — | complete | — |
| Synthesis method | — | LLM-verified | — |

### Interpretation constraints

- The comparison is **not a controlled model-only experiment**. Inference
  infrastructure changed between runs, and the confirmed relevant cohort
  differed: the hybrid run classified 4 postings as relevant versus 6
  historically, with 12 classification disagreements adjudicated in the
  final evidence audit (a mix of better-supported, historically
  better-supported, both-defensible and insufficient-evidence outcomes).
- Token reductions therefore reflect both the model change and the changed
  relevant cohort.
- No claim of universal classification accuracy improvement or
  statistically significant performance gain is made.
- Qwen's lower uncertainty rate (2 versus 8 uncertain classifications)
  represents stricter occupation matching, not measured accuracy
  improvement; its strictness may exclude adjacent legitimate roles.

## Latest live validation

A fresh live Streamlit research run — *software engineer, London, United
Kingdom* — executed the full production pipeline:

| Metric | Value |
| --- | --- |
| Relevance assessments | 15/15 completed (0 failed, 0 pending) |
| Confirmed exact matches | 5 |
| Occupational postings | 5 |
| Distinct employers | 3 |
| Skill assessments | 5/5 completed |
| Verified skill mentions | 0 |
| Usable salary observations | 1 (annual midpoint GBP 83,000; single observation) |
| Hiring outlook | Competitive, Low confidence (inconclusive) |
| Brief verification | VERIFIED |
| Execution status | COMPLETE |
| Synthesis method | LLM-verified (no fallback) |
| Clarification | Native HITL exercised (3 rounds) |
| Manifest integrity | 6/6 listed file SHA-256 hashes verified |
| Model allocation | orchestration `openai/gpt-oss-120b`, relevance `qwen/qwen3.8-27b`, skills `openai/gpt-oss-20b`, synthesis `openai/gpt-oss-120b` |

### Zero verified skills — diagnosis

All five confirmed relevant postings carried provider-returned **teaser
descriptions** (approximately 500 characters, ending in the Adzuna "…"
truncation marker). None contained explicit technical competency text, so
the model extracted no mentionable skills, nothing was rejected, and
evidence verification correctly produced zero verified mentions. This is
insufficient source evidence, not an extraction, validation or batching
defect; skills are never invented to fill the gap.

### Disclosed historical export defect

The run's persisted `skill_assessments.json` was empty because the
Streamlit worker's terminal-state whitelist omitted the
`skill_assessments` field. The defect was corrected (the whitelist now
carries the field, with offline regression coverage); the historical
artifact was preserved as-is and not reconstructed. The presentation and
export corrections from this audit have **not** been re-validated by
another live run — they have offline regression coverage only.

## Reproducing benchmarks

```bash
# Offline dry-run (no provider requests)
uv run python scripts/benchmark_inference.py --thread-id <uuid> --dry-run

# Live benchmark (explicit authorization required)
uv run python scripts/benchmark_inference.py --thread-id <uuid> --live
```

Candidate-model evaluation uses the same frozen dataset with isolated,
model-profile-specific storage:

```bash
uv run python scripts/evaluate_candidate_model.py --stage compatibility --thread-id <uuid> --dry-run
```

## Known limitations

- Posting-based analytics measure observed hiring activity, not candidate
  supply or hiring difficulty.
- Provider description truncation limits skill evidence depth.
- Salary disclosure is sparse; single observations are not market ranges.
- Classification accuracy against the historical reference was adjudicated
  qualitatively, not statistically.
- Benchmark artifacts predate subsequent presentation and export fixes.
