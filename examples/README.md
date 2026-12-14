# Examples

This directory will hold curated, verified research outputs produced by
TalentScout — real hiring briefs with their supporting artifacts, suitable
for demonstrating the end-to-end output format.

## Status

**Not yet populated.** Sample curation happens in Phase 7B. No fictional or
hand-written sample runs are included: every published example must be a
genuine, verified research output so the documented output format always
matches reality.

## Planned structure

```
examples/
└── <thread_id>/
    ├── hiring_brief.json      # verified structured brief
    ├── hiring_brief.md        # recruiter-facing Markdown report
    └── provenance.md          # curation notes (see requirements below)
```

## Provenance requirements

Each published example must record, in its `provenance.md`:

- The originating thread ID and research date.
- The effective model allocation used for the run.
- Brief verification status, execution status and synthesis method —
  **complete, verified runs only**; limited or failed executions are not
  published as examples.
- The assessment-count distribution (completed / failed / pending).
- Confirmation that no credentials or confidential request content are
  present. Posting descriptions remain as retrieved and are quoted for
  evidence; the original hiring request is published only with the
  requester's consent.

Nothing in this directory is generated or edited by hand beyond the
provenance notes; brief artifacts are copied verbatim from their verified
`artifacts/briefs/<thread_id>/` exports.
