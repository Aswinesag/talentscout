from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from talent_scout.schemas.skills import SkillCategory


@dataclass(frozen=True, slots=True)
class SkillDefinition:
    name: str
    category: SkillCategory
    aliases: tuple[str, ...]


def normalize_skill_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.casefold().strip()
    value = re.sub(r"\s+", " ", value)

    return value


SKILL_DEFINITIONS: tuple[SkillDefinition, ...] = (
    SkillDefinition(
        "Python",
        "technical",
        ("python", "python3", "python 3"),
    ),
    SkillDefinition(
        "JavaScript",
        "technical",
        ("javascript", "js", "ecmascript"),
    ),
    SkillDefinition(
        "TypeScript",
        "technical",
        ("typescript",),
    ),
    SkillDefinition(
        "Java",
        "technical",
        ("java",),
    ),
    SkillDefinition(
        "C++",
        "technical",
        ("c++", "cpp"),
    ),
    SkillDefinition(
        "C#",
        "technical",
        ("c#", "c sharp", "csharp"),
    ),
    SkillDefinition(
        "SQL",
        "technical",
        ("sql", "structured query language"),
    ),
    SkillDefinition(
        "PostgreSQL",
        "tool",
        ("postgresql", "postgres"),
    ),
    SkillDefinition(
        "MySQL",
        "tool",
        ("mysql",),
    ),
    SkillDefinition(
        "Microsoft SQL Server",
        "tool",
        ("sql server", "mssql", "microsoft sql server"),
    ),
    SkillDefinition(
        "MongoDB",
        "tool",
        ("mongodb", "mongo"),
    ),
    SkillDefinition(
        "React",
        "tool",
        ("react", "react.js", "reactjs"),
    ),
    SkillDefinition(
        "Node.js",
        "tool",
        ("node.js", "nodejs"),
    ),
    SkillDefinition(
        "Next.js",
        "tool",
        ("next.js", "nextjs"),
    ),
    SkillDefinition(
        "Docker",
        "tool",
        ("docker",),
    ),
    SkillDefinition(
        "Kubernetes",
        "tool",
        ("kubernetes", "k8s"),
    ),
    SkillDefinition(
        "AWS",
        "tool",
        ("aws", "amazon web services"),
    ),
    SkillDefinition(
        "Microsoft Azure",
        "tool",
        ("azure", "microsoft azure"),
    ),
    SkillDefinition(
        "Google Cloud",
        "tool",
        ("gcp", "google cloud", "google cloud platform"),
    ),
    SkillDefinition(
        "Git",
        "tool",
        ("git",),
    ),
    SkillDefinition(
        "CI/CD",
        "methodology",
        (
            "ci/cd",
            "cicd",
            "continuous integration and delivery",
            "continuous integration and deployment",
        ),
    ),
    SkillDefinition(
        "REST APIs",
        "technical",
        ("rest api", "rest apis", "restful api", "restful apis"),
    ),
    SkillDefinition(
        "Machine Learning",
        "technical",
        ("machine learning", "ml"),
    ),
    SkillDefinition(
        "Deep Learning",
        "technical",
        ("deep learning",),
    ),
    SkillDefinition(
        "Natural Language Processing",
        "technical",
        ("natural language processing", "nlp"),
    ),
    SkillDefinition(
        "Large Language Models",
        "technical",
        ("large language model", "large language models", "llm", "llms"),
    ),
    SkillDefinition(
        "Microsoft Excel",
        "tool",
        ("excel", "ms excel", "microsoft excel"),
    ),
    SkillDefinition(
        "Power BI",
        "tool",
        ("power bi", "powerbi", "microsoft power bi"),
    ),
    SkillDefinition(
        "Tableau",
        "tool",
        ("tableau",),
    ),
    SkillDefinition(
        "Apache Spark",
        "tool",
        ("apache spark", "spark"),
    ),
    SkillDefinition(
        "Apache Kafka",
        "tool",
        ("apache kafka", "kafka"),
    ),
    SkillDefinition(
        "Data Analysis",
        "technical",
        ("data analysis", "data analytics"),
    ),
    SkillDefinition(
        "Data Visualization",
        "technical",
        ("data visualization", "data visualisation"),
    ),
    SkillDefinition(
        "Agile",
        "methodology",
        ("agile", "agile methodology", "agile methodologies"),
    ),
    SkillDefinition(
        "Scrum",
        "methodology",
        ("scrum",),
    ),
    SkillDefinition(
        "Project Management",
        "methodology",
        ("project management",),
    ),
    SkillDefinition(
        "Communication",
        "interpersonal",
        ("communication", "communication skills"),
    ),
    SkillDefinition(
        "Stakeholder Management",
        "interpersonal",
        ("stakeholder management",),
    ),
    SkillDefinition(
        "Problem Solving",
        "interpersonal",
        ("problem solving", "problem-solving"),
    ),
)


def build_alias_index() -> dict[str, SkillDefinition]:
    index: dict[str, SkillDefinition] = {}

    for definition in SKILL_DEFINITIONS:
        aliases = (
            definition.name,
            *definition.aliases,
        )

        for alias in aliases:
            key = normalize_skill_key(alias)

            existing = index.get(key)

            if existing and existing != definition:
                raise ValueError(f"Conflicting skill alias: {alias}")

            index[key] = definition

    return index


ALIAS_INDEX = build_alias_index()


def resolve_skill(
    name: str,
    category: SkillCategory,
) -> SkillDefinition:
    key = normalize_skill_key(name)

    if not key:
        raise ValueError("Skill name cannot be empty.")

    definition = ALIAS_INDEX.get(key)

    if definition is not None:
        return definition

    normalized_name = unicodedata.normalize(
        "NFKC",
        name,
    ).strip()

    normalized_name = re.sub(
        r"\s+",
        " ",
        normalized_name,
    )

    return SkillDefinition(
        name=normalized_name,
        category=category,
        aliases=(normalized_name,),
    )


def skill_aliases(name: str) -> tuple[str, ...]:
    definition = ALIAS_INDEX.get(normalize_skill_key(name))

    if definition is None:
        return (name,)

    return (
        definition.name,
        *definition.aliases,
    )
