# TalentScout

TalentScout is a hiring-intelligence research agent that retrieves
live job postings, assesses their relevance against a hiring
request, extracts skill requirements, and produces an
evidence-verified hiring brief with demand, compensation and skills
analytics.

## Model configuration

TalentScout supports task-specific model allocation:

| Setting | Task | Default when unset |
| --- | --- | --- |
| `GROQ_MODEL` | Primary orchestration and clarification | required |
| `RELEVANCE_MODEL` | Posting relevance assessment | `GROQ_MODEL` |
| `SKILL_MODEL` | Skill extraction | `RELEVANCE_MODEL` |
| `SYNTHESIS_MODEL` | Report synthesis | `GROQ_MODEL` |

All models must resolve to non-empty identifiers; invalid
configurations are rejected at startup. The effective allocation is
recorded in sanitized execution metadata and artifact manifests.
API credentials are never exposed.

> The hybrid model profile (different models per task) is
> **experimental** until live validation is completed. Separate
> model identifiers do not guarantee independent provider quotas;
> admission accounting is shared conservatively across models.

See `docs/configuration_profiles.md` for details.
