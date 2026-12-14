# Examples

Genuine, verified research outputs produced by TalentScout. Every report
file is a byte-identical copy of a historical verified artifact; no sample,
transcript or analytical result is fabricated.

## Samples

### [01 — Clear request](01-clear-request/README.md)

**"Data Analyst in Bangalore"** — a request clear enough to proceed
directly to research. Live Adzuna retrieval (50 raw / 20 retained postings),
20/20 relevance assessments, 6 confirmed exact matches across 5 employers,
6/6 skill assessments with 24 unique verified skills, no disclosed salary
observations. Verified brief, LLM-verified synthesis. Historical run
(13 December 2026); execution status and model allocation were not recorded
at that time.

Files: [`hiring_brief.json`](01-clear-request/hiring_brief.json) ·
[`hiring_brief.md`](01-clear-request/hiring_brief.md) ·
[`request.json`](01-clear-request/request.json) ·
[`provenance.json`](01-clear-request/provenance.json)

### [02 — Ambiguous request with clarification](02-ambiguous-request/README.md)

**"I need to hire an engineer in London."** — ambiguous (missing
discipline, ambiguous location). Native LangGraph HITL clarification ran
three rounds with three individual questions before research resumed in the
same thread. Live retrieval (50 raw / 15 retained), 15/15 relevance
assessments, 5 confirmed matches across 3 employers, one usable salary
observation (GBP 83,000 annual midpoint), 5/5 skill assessments with zero
verified skill mentions (provider-truncated teaser descriptions — an honest
outcome, not a failure). Verified brief, complete execution, LLM-verified
synthesis. Fresh-generation run (14 December 2026) with the accepted hybrid
model allocation recorded.

Files: [`hiring_brief.json`](02-ambiguous-request/hiring_brief.json) ·
[`hiring_brief.md`](02-ambiguous-request/hiring_brief.md) ·
[`request.json`](02-ambiguous-request/request.json) ·
[`clarification_transcript.json`](02-ambiguous-request/clarification_transcript.json) ·
[`provenance.json`](02-ambiguous-request/provenance.json)

## Comparison

| Aspect | 01 — Clear request | 02 — Ambiguous request |
| --- | --- | --- |
| Clarification | none required | 3 rounds / 3 questions (HITL) |
| Retained postings | 20 | 15 |
| Confirmed exact matches | 6 | 5 |
| Distinct employers | 5 | 3 |
| Salary disclosure | 0 of 6 | 1 of 5 (GBP 83,000) |
| Skill assessments | 6/6, 24 unique verified skills | 5/5, 0 verified skills (truncated source text) |
| Hiring outlook | Competitive, Low confidence | Competitive, Low confidence |
| Execution status | not recorded (historical) | complete |
| Synthesis | LLM-verified | LLM-verified |
| Model allocation recorded | no | yes (hybrid profile) |

## Provenance and safety

- Report files are byte-identical copies; every transformation (curated
  `request.json`, verbatim transcript extraction) is documented in each
  `provenance.json`.
- Provenance records list original artifact SHA-256 hashes, published file
  hashes, verification status (historical record versus fresh offline
  checks) and every historical compatibility limitation.
- The current production verifier cannot replay full verification on these
  historical artifacts (compatibility limitation, documented per sample);
  their recorded verification reports remain the authority. Verification
  status was never silently upgraded.
- No credentials, private user information, raw provider datasets or full
  posting descriptions are published. Job advertisements are not assumed
  redistributable; only minimal derived analytical outputs with short
  evidence quotations are included.

## Historical limitations

- Both runs predate parts of the final correction set: 01 predates
  execution-status and model-allocation manifest recording; 02 predates the
  Streamlit skill-assessment persistence fix (its per-assessment export is
  empty) and the final overview presentation corrections.
- Underlying posting descriptions were provider-truncated teasers in both
  runs, bounding skill-evidence depth.

## Supplementary benchmark

[benchmark/](benchmark/README.md) — a 20-posting frozen-dataset replay with
live inference comparing the hybrid allocation against the historical
baseline (supplementary engineering evidence, not an end-to-end research
example; the frozen dataset itself is not published).
