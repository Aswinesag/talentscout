import argparse
import json
from collections import Counter
from pathlib import Path


def load_json(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit stored retrieval decisions."
    )

    parser.add_argument("thread_id")

    parser.add_argument(
        "--verdict",
        choices=[
            "all",
            "relevant",
            "irrelevant",
            "uncertain",
        ],
        default="all",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    directory = (
        Path("artifacts")
        / "retrieval"
        / args.thread_id
    )

    if not directory.is_dir():
        print("[ERROR] Retrieval directory not found.")
        return 1

    postings = load_json(
        directory / "raw_postings.json"
    )

    decisions = load_json(
        directory / "relevance_decisions.json"
    )

    attempts = load_json(
        directory / "search_attempts.json"
    )

    plan = load_json(
        directory / "search_plan.json"
    )

    posting_index = {
        posting["posting_id"]: posting
        for posting in postings
    }

    counts = Counter(
        decision["verdict"]
        for decision in decisions
    )

    print("=" * 70)
    print("TALENTSCOUT | RELEVANCE QUALITY AUDIT")
    print("=" * 70)

    print(f"\nRole: {plan['primary_title']}")
    print(f"Location: {plan['location']}")
    print(f"Unique postings: {len(postings)}")
    print(f"Decisions: {len(decisions)}")

    print("\nVERDICT DISTRIBUTION")

    for verdict, count in counts.items():
        print(f"{verdict}: {count}")

    print("\nSEARCH ATTEMPTS")

    for attempt in attempts:
        print(
            f"Attempt={attempt['attempt']} | "
            f"Title={attempt['title']} | "
            f"Page={attempt['page']} | "
            f"Days={attempt['lookback_days']} | "
            f"Received={attempt['received_count']} | "
            f"New={attempt['new_unique_count']} | "
            f"Status={attempt['status']}"
        )

    print("\nCLASSIFICATION DETAILS")

    displayed = 0

    for decision in decisions:
        verdict = decision["verdict"]

        if (
            args.verdict != "all"
            and verdict != args.verdict
        ):
            continue

        posting = posting_index.get(
            decision["posting_id"]
        )

        if posting is None:
            continue

        if displayed >= args.limit:
            break

        displayed += 1

        print("\n" + "-" * 70)

        print(
            f"{displayed}. {posting['title']}"
        )

        print(
            f"Company: {posting.get('company')}"
        )

        print(
            f"Location: {posting.get('location')}"
        )

        print(
            f"ID: {posting['posting_id']}"
        )

        print(f"Verdict: {verdict}")

        print(
            f"Reason: {decision['reason']}"
        )

        print(
            f"Work mode: {posting.get('work_mode')}"
        )

        print(
            f"Salary minimum: "
            f"{posting.get('salary_min')}"
        )

        print(
            f"Salary maximum: "
            f"{posting.get('salary_max')}"
        )

        print(
            f"Salary predicted: "
            f"{posting.get('salary_is_predicted')}"
        )

        description = posting.get(
            "description", ""
        )

        print(
            f"\nDescription:\n{description[:1800]}"
        )

    print("\n" + "=" * 70)
    print(f"Displayed {displayed} records.")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())