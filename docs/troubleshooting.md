# Troubleshooting

Practical diagnoses for the failures TalentScout is designed to produce
safely. Technical diagnostics are always secondary to the human-readable
message shown in the UI.

## "Provider cooldown registered | Ns"

**What it means.** The provider reported a rate-limit response; admission
control registered a cooldown (honouring provider Retry-After values when
available) and waits up to `RELEVANCE_MAX_WAIT_SECONDS`.

**What to do.**

- If the cooldown exceeds the configured waiting allowance, processing
  stops and the run completes as **limited** — this is correct behaviour,
  not a crash.
- Reduce `SEARCH_TARGET_POSTINGS`, or use the quick demonstration profile.
- Free-tier Groq quotas (about 6,000–7,000 TPM at 20 RPM) admit roughly one
  to two relevance batches per minute; long waits are expected at volume.
- Cooldowns are never bypassed and requests are never automatically
  restarted.

## Execution reported as "limited"

A verified brief with limited execution means research did not finish
completely: some assessments failed or remained pending, or a provider
cooldown stopped processing. The report displays the assessment
distribution (completed / failed / pending) prominently. Read the
limitation notes before acting on the findings; the analytics describe
only the verified cohort.

## Hiring brief generation failed validation

`EvidenceVerificationError: Hiring outlook differs from trusted analytics`
and similar messages mean the assembled brief did not match the trusted
evidence catalog field by field. The graph fails safely: no unverified
brief is exported as verified, and the original research inputs (retrieval,
analytics) are preserved under the thread ID for offline reproduction.

This is a safety property, not a data-loss event. Re-running the reporting
stage from preserved artifacts reproduces the failure deterministically;
report the thread ID when investigating.

## "Raw provider posting count is unavailable"

Offline reproduction of a failed report requires the original retrieval
state. If the reproduction command reports this error, the thread's
retrieval artifacts were not persisted (older runs predate artifact
persistence on failure). The failure cannot be reproduced from unavailable
inputs; do not fabricate them.

## Clarification loop or unresolved request

- The intake node clarifies at most `MAX_CLARIFICATION_ROUNDS` times; an
  unresolvable request ends as unresolved. Submit a more specific request
  (role, discipline, location) to avoid the loop.
- Answers given through the UI or CLI resume the same thread via
  `Command(resume=...)`. Restarting the process mid-clarification loses the
  in-memory graph state (the in-memory checkpointer does not resume across
  processes); completed provider assessments, however, are durable and are
  restored on resume.

## Skill findings are empty despite completed assessments

Zero verified skill mentions is a legitimate, reported outcome when the
provider-supplied posting descriptions contain no explicit competency text
(Adzuna often returns truncated teaser descriptions ending in "…").
Evidence verification correctly rejects nothing because nothing verifiable
exists. This is not a defect in extraction or validation, and skills are
never invented to fill the gap.

## Export failed / artifacts missing

- Export failures never invalidate a verified in-memory report; downloads
  remain available in the session. The failure is recorded and surfaced
  (`export_error`), never suppressed.
- Artifact directories are keyed by the actual thread ID. If a run's
  terminal state predates a persistence fix, its historical artifacts may
  be incomplete; they are preserved as-is and never reconstructed.
- Checkpoint and artifact directories are git-excluded; deleting a thread
  directory removes recovery capability for that thread only.

## Resume rejects cached assessments

`CheckpointMismatchError` means the durable checkpoint fingerprint
(task, policy version, model identity, prompt, schemas, constraints,
posting content) no longer matches — most commonly after changing
`RELEVANCE_MODEL` or `SKILL_MODEL`. The affected work is re-executed under
the new model; the checkpoint files are left untouched. This is intended
behaviour: incompatible cached results are never restored.

## Common configuration errors

| Symptom | Cause | Fix |
| --- | --- | --- |
| Startup rejection: empty resolved model | `GROQ_MODEL` unset, or an override resolves to empty after inheritance | Set `GROQ_MODEL`; verify override spelling |
| Retrieval fails immediately | Missing/incorrect Adzuna credentials | Check `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` |
| All inference calls fail | Invalid Groq key | Check `GROQ_API_KEY` |
| Resume does nothing | `ENABLE_DURABLE_RECOVERY` not enabled | Set `ENABLE_DURABLE_RECOVERY=true` |
| Runs are very slow | Free-tier TPM/RPM admission waits | Expected; reduce volume or raise quotas to values your provider contract supports |

## Diagnostics

Offline, provider-free diagnostics:

```bash
uv run python scripts/check_environment.py
uv run python scripts/validate_terminal_flow.py
uv run python scripts/benchmark_inference.py --thread-id <uuid> --dry-run
uv run python scripts/evaluate_candidate_model.py --stage compatibility --thread-id <uuid> --dry-run
```

Nothing here performs live provider calls unless a command is given an
explicit `--live` flag.
