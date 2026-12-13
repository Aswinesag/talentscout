# Recovery — capabilities, guarantees and limitations

TalentScout distinguishes two kinds of recovery:

1. **Durable assessment recovery** — assessment-level results
   (relevance decisions, skill assessments) are persisted in
   durable checkpoints and restored on a later run.
2. **Durable LangGraph execution recovery** — resuming the
   graph execution itself from a LangGraph checkpointer.

## What is recoverable

- **Completed relevance assessments.** After each successfully
  verified batch, completed `RelevanceDecision` records are
  persisted immediately to
  `artifacts/checkpoints/<thread_id>/relevance/round_NNN.json`.
  On a later run with a compatible fingerprint, those postings
  are not re-invoked on the provider.
- **Completed skill assessments.** After each successfully
  verified skill batch, completed `PostingSkillAssessment`
  records are persisted to
  `artifacts/checkpoints/<thread_id>/skills.json`. A completed
  assessment with zero verified skills is still a valid
  completed assessment and is restored.
- **Cumulative invocation accounting.** Reserved provider calls
  are persisted (per durable store and in
  `execution_metadata.json` under `invocation_accounting`).
  A previously reserved invocation remains charged after a
  restart; an interrupted reservation is accounted for
  conservatively. An incompatible assessment cache can never
  grant a fresh call budget.
- **Validated retrieval snapshots.** After retrieval, the
  normalized postings, search plan, round, active window and
  search attempts are persisted atomically to
  `artifacts/checkpoints/<thread_id>/retrieval_snapshot.json`.
  On a compatible recovery run, the snapshot is reused and no
  new Adzuna requests are issued.

## What is not recoverable

- **Cross-process LangGraph execution resumption.** The default
  checkpointer is in-memory (`InMemorySaver`). Interrupted graph
  execution does not resume from the interrupted node in a new
  process; recovery re-enters the pipeline and relies on the
  assessment-level and snapshot-level mechanisms above. Do not
  represent this as full graph checkpoint recovery.
- **Failed or pending assessments.** Only `completed`
  assessments are restored. Failed and pending work is
  re-executed within the bounded attempt logic.
- **Assessments whose fingerprint changed.** Checkpoint
  fingerprints cover the task, assessment policy version,
  actual model identity, prompt, response/assessment schemas,
  hiring constraints and posting content. If any of these
  changed, the checkpoint is rejected — never silently
  overwritten. Search broadening changes the posting collection
  and therefore uses a separate checkpoint identity per
  retrieval round (`relevance/round_NNN.json`), so unrelated
  completed assessments from earlier rounds are preserved.

## Resuming with a different model profile

Because model identity is part of every fingerprint, resuming a
run after changing `RELEVANCE_MODEL`, `SKILL_MODEL` or
`SYNTHESIS_MODEL` rejects all cached assessments for the affected
tasks and re-executes them under the new model. Completed
assessments from other tasks whose model did not change are
preserved. Historical artifacts are never reinterpreted under a
new model identity, and the model change never silently passes
fingerprint validation.

## How to resume

```cmd
uv run talentscout --resume <original_thread_id>
```

The original canonical thread ID (UUID) is preserved; recovery
never generates a new thread ID. Resume requires
`ENABLE_DURABLE_RECOVERY=true`.

## What happens when a fingerprint changes

The store raises `CheckpointMismatchError`. The incompatibility
is reported as a retrieval warning, recovery stays disabled for
that stage, and the affected work is re-executed. The checkpoint
file is left untouched. Corrupted invocation accounting metadata
stops recovery with an actionable error instead of proceeding
with a fresh budget.

## How invocation budgets are preserved

- Each durable store persists `calls_reserved` atomically before
  a provider invocation (reserve-then-persist); persistence
  failure aborts the invocation.
- Execution-level cumulative accounting is persisted per task in
  `execution_metadata.json`. On restore, the effective used-call
  count is the maximum of the in-state count, the durable store
  reservation and the persisted execution accounting, so neither
  a restart nor search broadening can reset the global budget.
- Requests rejected before provider invocation are not counted
  as completed model calls.

## Single-writer limitations

The checkpoint store is single-writer per thread directory.
Concurrent writers to the same checkpoint are not supported and
no distributed locking is implemented. Do not run two resume
operations against the same thread ID simultaneously.

## Checkpoint retention and deletion

Checkpoints are written under `artifacts/checkpoints/` (git
excluded). They are never deleted or rotated automatically.
Deleting a thread directory removes its recovery capability for
that thread only; it does not affect other threads. Removing
`execution_metadata.json` resets execution-level accounting and
is only safe when no budget must be preserved.
