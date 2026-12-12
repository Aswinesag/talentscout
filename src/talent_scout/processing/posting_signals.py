import re

NON_VACANCY_PATTERNS = (
    r"\bnot roles we have been formally instructed on\b",
    r"\bno current vacancies\b",
    r"\bno active vacancies\b",
    r"\bno immediate vacancies\b",
    r"\bnot currently hiring\b",
    r"\bnot an active vacancy\b",
    r"\bnot a current vacancy\b",
    r"\bnot a live vacancy\b",
    r"\bexpression of interest only\b",
    r"\bfor future opportunities only\b",
)

AI_TRAINING_TITLE_PATTERNS = (
    r"\bai trainer\b",
    r"\bai training specialist\b",
    r"\bai model evaluator\b",
    r"\bai response evaluator\b",
    r"\bdata annotator\b",
    r"\bai data annotator\b",
)

HYBRID_PATTERNS = (
    r"\bhybrid\b",
    r"\bflexible hybrid\b",
    r"\bhybrid working\b",
    r"\b[1-4]\s+days?\s+(?:a|per)\s+week\s+in\s+"
    r"(?:the\s+|an\s+|our\s+)?office\b",
)

REMOTE_PATTERNS = (
    r"\bfully remote\b",
    r"\b100\s*%\s*remote\b",
    r"\bremote[- ]first\b",
    r"\bwork from home\b",
    r"\bremote role\b",
    r"\bremote position\b",
)

ONSITE_PATTERNS = (
    r"\bfully on[- ]?site\b",
    r"\bon[- ]?site only\b",
    r"\b100\s*%\s*on[- ]?site\b",
    r"\boffice[- ]based role\b",
    r"\bfive days a week in the office\b",
)

NEGATED_MODE_PATTERNS = (
    r"\bnot (?:a )?(?:fully )?(?:remote|hybrid)\b",
    r"\bno remote working\b",
    r"\bno hybrid working\b",
    r"\bremote working is not available\b",
    r"\bhybrid working is not available\b",
)


def normalize_signal_text(value: str) -> str:
    return " ".join(value.casefold().split())


def find_signal(
    text: str,
    patterns: tuple[str, ...],
) -> str | None:
    normalized = normalize_signal_text(text)

    for pattern in patterns:
        match = re.search(pattern, normalized)

        if match:
            return match.group(0)

    return None


def detect_non_vacancy(
    description: str,
) -> str | None:
    return find_signal(
        description,
        NON_VACANCY_PATTERNS,
    )


def detect_ai_training_role(
    title: str,
) -> str | None:
    return find_signal(
        title,
        AI_TRAINING_TITLE_PATTERNS,
    )


def infer_work_mode(
    title: str,
    description: str = "",
) -> str:
    """Infer an explicitly supported work arrangement.

    Ambiguous or contradictory evidence remains unknown.
    """

    title_text = normalize_signal_text(title)
    description_text = normalize_signal_text(description)

    combined = f"{title_text} {description_text}"

    if find_signal(combined, NEGATED_MODE_PATTERNS):
        return "unknown"

    hybrid = bool(find_signal(combined, HYBRID_PATTERNS))

    remote = bool(
        find_signal(combined, REMOTE_PATTERNS) or re.search(r"\bremote\b", title_text)
    )

    onsite = bool(
        find_signal(combined, ONSITE_PATTERNS)
        or re.search(
            r"\b(?:on[- ]?site|office[- ]based)\b",
            title_text,
        )
    )

    modes = [
        mode
        for mode, detected in (
            ("hybrid", hybrid),
            ("remote", remote),
            ("onsite", onsite),
        )
        if detected
    ]

    if len(modes) == 1:
        return modes[0]

    return "unknown"
