"""Fuzz generate_hiring_brief over realistic zero-match shapes."""
import itertools
import random

from datetime import UTC, datetime, timedelta

from repro_matrix import (  # noqa: F401
    REF,
    ScriptedModel,
    build,
    posting,
    skill_assessment,
)
from talent_scout.reporting.assembler import generate_hiring_brief
from talent_scout.reporting.selection import DiscretionarySelection

random.seed(7)

SHAPES = []
for occ in ("empty", "full"):
    for comp in (20, 18, 15):
        for failed, pending in ((0, 0), (2, 0), (0, 2), (5, 3)):
            for skills in ("none", "completed"):
                if skills == "completed" and occ == "empty":
                    continue
                if occ == "full" and (failed or pending):
                    continue
                comp = 20 - failed - pending
                coverage = (
                    "incomplete"
                    if (failed or pending)
                    else ("limited" if occ == "full" else "empty")
                )
                SHAPES.append(
                    {
                        "occupational": occ,
                        "coverage": coverage,
                        "completed": comp,
                        "failed": failed,
                        "pending": pending,
                        "skills": skills,
                    }
                )

# Random LLM selections referencing real or bogus ids, valid or malformed.
LLM_OUTPUTS = [
    None,
    {},
    [],
    "garbage",
    {"demand_evidence_ids": [], "skill_evidence_ids": []},
    {"demand_evidence_ids": ["exact_match.demand.employers"], "skill_evidence_ids": []},
    {"demand_evidence_ids": ["nope"], "skill_evidence_ids": ["also.nope"]},
    DiscretionarySelection(demand_evidence_ids=[], skill_evidence_ids=[]).model_dump(
        mode="json"
    ),
]

fails = 0
for shape, llm_out in itertools.product(SHAPES, LLM_OUTPUTS):
    state, _ = build(shape)
    llm = None
    if llm_out is not None:
        llm = ScriptedModel([llm_out, llm_out])
    try:
        result = generate_hiring_brief(
            state, "9be9f7a3-8e69-45f3-8c57-fb8387475f7c", llm=llm
        )
    except Exception as exc:
        fails += 1
        print("ESCAPE:", shape, type(llm_out).__name__, type(exc).__name__, str(exc)[:140])

print("total shapes:", len(SHAPES) * len(LLM_OUTPUTS), "escapes:", fails)
