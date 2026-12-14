# Usage

This document explains how to configure TalentScout, run research through
the Streamlit frontend or the CLI, and interpret the results.

## Configure credentials

1. Copy `.env.example` to `.env` (never commit the real file).
2. Provide the required credentials:

   | Variable | Required for | Notes |
   | --- | --- | --- |
   | `GROQ_API_KEY` | all model inference | Groq console key; never logged or exported |
   | `ADZUNA_APP_ID` | retrieval | Adzuna app ID (public identifier) |
   | `ADZUNA_APP_KEY` | retrieval | Adzuna secret key |
   | `GROQ_MODEL` | all runs | must resolve to a non-empty identifier |

3. Optionally set task-specific overrides: `RELEVANCE_MODEL`,
   `SKILL_MODEL`, `SYNTHESIS_MODEL`. Unset settings inherit the legacy
   allocation (skills follow `RELEVANCE_MODEL`, synthesis follows
   `GROQ_MODEL`). Synthesis never inherits the relevance model.
4. Verify the environment:

   ```bash
   uv run python scripts/check_environment.py
   ```

## Launch the application

```bash
uv run streamlit run app.py
```

The sidebar exposes the research form, effective research configuration
(targets, model names, waiting allowance — never credentials), and an
artifact inspector for previously verified runs under
`artifacts/briefs/`.

## Submit a hiring request

**Clear request example:**

> Data Analyst in London, United Kingdom

**Ambiguous request example:**

> Analyst

Ambiguous requests are a feature, not an error. The intake node pauses the
graph with structured clarification questions (for example: which
discipline, which country). Answer the questions in the UI or terminal; the
run resumes in the same thread with the answers recorded in the run notes.
After `MAX_CLARIFICATION_ROUNDS` rounds, an unresolvable request terminates
with an explicit "unresolved" outcome instead of fabricated assumptions.

## Interpret the findings

### Demand

- **Exact-match postings** are the confirmed cohort: postings whose
  evidence supports every mandatory constraint. Demand counts, employer
  distribution and posting recency describe this cohort.
- **Occupational postings** are the broader occupation cohort used when
  exact matches are too sparse.
- Every count carries its **supporting posting count and denominator**;
  percentages are within-cohort shares, never market estimates.

### Salary

- Salary provenance is separated into **disclosed**, **predicted** and
  **unknown**. Analytics use disclosed observations only.
- A salary midpoint from one observation is reported as a single observed
  advertisement, not a market range. Salary absence is distinguished from
  a zero salary.

### Skills

- Only **verified** skill mentions — verbatim-quoted posting text — feed
  skill frequencies and recommendations.
- Zero verified skills on a completed assessment is a legitimate outcome
  (for example, provider-truncated descriptions with no explicit
  competency text); it is reported as such and never treated as an
  analytical failure.
- Recommendations that lack supporting evidence are presented as
  precautionary guidance, not market-backed conclusions.

### Confidence and outlook

- Confidence labels reflect evidence volume and consistency for the
  observed sample.
- The hiring outlook is a three-class heuristic (Favourable / Competitive /
  Hard to fill) over posting activity. A low-confidence outlook is
  explicitly presented as inconclusive, never as a definitive market
  finding.

## Download reports

Every verified run exposes:

- **Markdown report** — the recruiter-facing brief with executive summary,
  findings, recommendations and the full methodology limitation list.
- **JSON report** — the complete structured brief, evidence catalog and
  run notes.
- Persisted artifacts under `artifacts/briefs/<thread_id>/`,
  `artifacts/analytics/<thread_id>/` and
  `artifacts/retrieval/<thread_id>/`, with an integrity manifest
  (per-file SHA-256 hashes).

## Recognize execution statuses

| Status | Meaning |
| --- | --- |
| **Complete** | Research finished: retrieval, assessments and analytics ran to finalization within budgets. |
| **Limited** | Research produced a verified brief (or partial artifacts) with incomplete coverage — provider cooldowns, failed or pending assessments, or reduced cohort size. The incompleteness is displayed prominently. |
| **Failed** | A node failed safely (for example, brief verification mismatch). Validated research artifacts are preserved under the actual thread ID; no unverified brief is exported as verified. |

A historical-artifact label applies only to previously persisted runs; a
fresh live run is never classified as historical research.

## Handle provider quota restrictions

- Admission control reserves tokens before each provider call and waits
  bounded amounts on rate-limit responses (honouring provider Retry-After
  values).
- When a reported cooldown exceeds `RELEVANCE_MAX_WAIT_SECONDS`, processing
  stops and the run is classified as limited. Cooldowns are never bypassed
  and requests are never automatically restarted.
- Reduce `SEARCH_TARGET_POSTINGS`, lower batch counts, or choose the quick
  demonstration profile ([docs/configuration_profiles.md](configuration_profiles.md))
  when free-tier quotas cannot sustain your workload.
- All models share one conservative limiter: a cooldown from any model
  blocks every task.

## Recover interrupted work

```bash
uv run talentscout --resume <original_thread_id>
```

Resume requires `ENABLE_DURABLE_RECOVERY=true` and the original canonical
thread ID. Compatible completed assessments (relevance per retrieval round,
skills) and validated retrieval snapshots are restored; failed and pending
assessments are re-executed within bounded attempts. This is assessment
recovery — not full graph-state resumption from a persistent checkpointer.
Details: [docs/recovery.md](recovery.md).

## Select a research profile

| Goal | Profile |
| --- | --- |
| Fast end-to-end demonstration | Quick demonstration (50 postings) |
| Standard research | Default configuration (250 postings) |
| High-volume research | Large-volume profile — requires paid-tier quotas |
| Cost-optimised inference | Hybrid model profile (validated) |

See [docs/configuration_profiles.md](configuration_profiles.md) for the
exact settings and the completion arithmetic for each profile.

## Known limitations

1. Job postings measure observed hiring activity, not candidate supply.
2. Provider descriptions may be truncated (Adzuna returns teaser
   descriptions), which can legitimately yield zero verified skills.
3. Salary disclosure is sparse; a single salary observation is not a
   market range.
4. Confidence and hiring outlook are heuristic policies over the observed
   sample.
5. Evidence matching is verbatim substring verification, not a guarantee
   of semantic correctness.
6. Qwen's strict occupation matching may exclude adjacent legitimate
   roles; the hybrid benchmark recorded 12 classification disagreements
   against its historical reference.
7. Intake, planning and retrieval agent turns invoke the orchestration
   model outside the shared analytical admission controller.
8. Provider quotas can affect runtime and completeness; large-scale live
   runs are not established (large-dataset handling has offline coverage
   only).
9. Cross-process recovery is assessment recovery, not persistent graph
   resumption.
10. Per-assessment model identity is not individually persisted; the
    effective allocation is recorded per run.
11. Historical artifacts may predate subsequent fixes (for example, the
    corrected Streamlit skill-assessment terminal-state whitelist).
