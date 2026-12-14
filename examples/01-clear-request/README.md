# Example 01 — Clear hiring request

A genuine end-to-end research run that required **no clarification**: the
request contained enough information to proceed directly to research.

## Original hiring request

> Data Analyst in Bangalore

## Clarification

Not required. The request resolved directly to role "Data Analyst",
location Bangalore (India), 30-day research window.

## Resolved research scope

| Stage | Result |
| --- | --- |
| Retrieval | 50 live Adzuna postings received, 20 retained |
| Relevance assessment | 20/20 completed (0 failed, 0 pending) |
| Confirmed exact matches | 6 (3 additional assessments stayed semantically uncertain and were excluded) |
| Occupational cohort | 6 postings |
| Skill assessment | 6/6 completed, 24 unique verified skills |
| Salary disclosure | 0 of 6 postings disclosed a salary (reported as unavailable, not zero) |
| Hiring outlook | Competitive, Low confidence |

## Main findings

Five distinct employers in a six-posting exact-match sample (Cisco 2,
Kyndryl, Labcorp, Stanley Black and Decker, Target — one each). No
disclosed salary observations. Twenty-four distinct verified skills led by
domain and methodology mentions (for example Supply Chain, advanced
analytics, Automation). The competitive outlook is explicitly inconclusive.

## Execution provenance

- Thread ID: `17897213-a3b3-4c21-bee9-c1fcb4aaec65`
- Research date: 13 December 2026 (live Adzuna retrieval, live Groq inference)
- Brief verification: **verified** (recorded at run time, schema 4.0)
- Synthesis method: LLM-verified
- Execution status and model allocation: **not recorded** — this run
  predates those manifest fields; see `provenance.json`.

## Material limitations

- Historical run: the production verifier of the current codebase cannot
  re-play full verification on it; the recorded verification report and
  6/6 manifest SHA-256 hashes are the preserved evidence.
- Provider-returned posting descriptions were truncated teasers; skill
  findings reflect that evidence depth.
- Six postings is a small sample; percentages are within-cohort shares,
  not market estimates.

## Files

- [`request.json`](request.json) — curated request metadata
- [`hiring_brief.json`](hiring_brief.json) — verified structured brief (byte-identical copy)
- [`hiring_brief.md`](hiring_brief.md) — recruiter-facing report (byte-identical copy)
- [`provenance.json`](provenance.json) — full provenance record
