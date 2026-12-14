# Configuration profiles

TalentScout's inference budget is bounded by four interacting
settings: the search target, the model-call budgets, the batch
sizes, and the provider rate limits (RPM/TPM). This document
provides validated starting profiles and states plainly where a
workload cannot realistically complete.

## How the budgets interact

A relevance run needs approximately:

```
batches  = ceil(retained_postings / relevance_batch_size)
minutes  >= batches * reserved_tokens_per_batch / tokens_per_minute
calls    >= batches (+ retries and recursive splits)
```

With the default calibration (batch size 3, roughly 3,500-4,500
reserved tokens per batch) and free-tier limits of
6,000-7,000 TPM at 20 RPM, admission waits dominate: expect
one to two batches per minute.

- **Nominal 250-posting workload (defaults):** about 84
  relevance batches. The call count fits the default budget of
  120 only if retries and splits stay rare; a single
  rate-limit cooldown can push total inference past one hour.
  Completion is possible but not comfortable.
- **Nominal 400-posting workload (defaults):** at least 134
  batches, which exceeds the default 120-call relevance budget
  before any retry. A 400-posting live run cannot complete
  under the default configuration.

Analytics for 201, 250 and 400 postings is fully tested
offline with production schemas and analytical functions. Full
live inference at 400 postings remains unverified.

## Profile 1 — Quick demonstration

Suitable for a fast end-to-end demonstration run.

```env
SEARCH_TARGET_POSTINGS=50
SEARCH_MIN_POSTINGS=20
SEARCH_MAX_POSTINGS=60
RELEVANCE_BATCH_SIZE=3
RELEVANCE_MAX_MODEL_CALLS=40
SKILL_MAX_MODEL_CALLS=25
```

Expected: roughly 17 relevance batches; completes well within
free-tier quotas in minutes.

## Profile 2 — Standard research (default)

The repository default configuration:

```env
SEARCH_TARGET_POSTINGS=250
SEARCH_MIN_POSTINGS=50
SEARCH_MAX_POSTINGS=400
RELEVANCE_BATCH_SIZE=3
RELEVANCE_MAX_MODEL_CALLS=120
SKILL_MAX_MODEL_CALLS=40
```

Expected: completes with moderate wait times; sensitive to
retries. If rate-limit events occur, expect the execution to
be classified as limited rather than complete.

## Profile 3 — Large-volume research

Requires a paid provider tier. Do not assume free-tier quotas
can complete this profile.

```env
SEARCH_TARGET_POSTINGS=400
SEARCH_MIN_POSTINGS=100
SEARCH_MAX_POSTINGS=600
RELEVANCE_BATCH_SIZE=4
RELEVANCE_MAX_MODEL_CALLS=200
SKILL_MAX_MODEL_CALLS=80
RELEVANCE_TOKENS_PER_MINUTE=30000
RELEVANCE_REQUESTS_PER_MINUTE=40
RELEVANCE_MAX_WAIT_SECONDS=300
```

Only raise `RELEVANCE_TOKENS_PER_MINUTE` and
`RELEVANCE_REQUESTS_PER_MINUTE` to values your provider
contract actually supports. This profile does not guarantee
completion under free-tier provider quotas.

## Model allocation profiles

Tasks can use different models via `RELEVANCE_MODEL`,
`SKILL_MODEL` and `SYNTHESIS_MODEL`. Unset settings inherit the
legacy allocation (skills follow `RELEVANCE_MODEL`, synthesis
follows `GROQ_MODEL`; synthesis never inherits the relevance
model).

The hybrid profile below completed live validation: a full
20-posting benchmark with 20/20 relevance completion, 4/4 skill
completion, a verified hiring brief with complete execution and
LLM-verified synthesis, and zero rate-limit events
([docs/benchmarks.md](benchmarks.md)).

```env
# Validated hybrid profile (accepted production allocation)
GROQ_MODEL=openai/gpt-oss-120b      # orchestration + synthesis
RELEVANCE_MODEL=qwen/qwen3.8-27b    # relevance assessment
SKILL_MODEL=openai/gpt-oss-20b      # skill extraction
```

Notes:

- Separate model identifiers do **not** guarantee independent
  provider quotas. Admission accounting shares one conservative
  limiter across models; a provider-reported cooldown blocks all
  tasks regardless of model.
- Model identity is part of every durable assessment fingerprint.
  Switching models invalidates cached assessments for the affected
  task; resuming a run with a different model profile re-runs
  those assessments rather than restoring incompatible results.
- No automatic model fallback exists. A provider failure under one
  model produces limited execution; it never retries with another
  model.

## Constraints that are never relaxed

- Provider limits must match the provider's real supported
  values; they are never raised to shorten benchmarks.
- Batch sizes and output budgets keep enough headroom for the
  complete structured response; structured responses are never
  truncated to meet a token target.
- The reconciliation mode stays `conservative` in production;
  `buffered_actual` is an explicit, experimental opt-in.
