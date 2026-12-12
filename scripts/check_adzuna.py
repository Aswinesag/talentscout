# ruff: noqa: E402
from dotenv import load_dotenv

load_dotenv(override=True)

import argparse
from collections import Counter

import httpx

from talent_scout.config import get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify live Adzuna job retrieval.")

    parser.add_argument("--country", default="us")
    parser.add_argument("--role", default="Data Analyst")
    parser.add_argument("--location", default="Austin")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        choices=range(1, 51),
    )

    args = parser.parse_args()

    print("=" * 60)
    print("TALENTSCOUT | ADZUNA API VERIFICATION")
    print("=" * 60)

    try:
        settings = get_settings()
        settings.validate_jobs_credentials()

    except Exception:
        print("[FAIL] Check your Adzuna credentials and application configuration.")
        return 1

    endpoint = (
        f"{str(settings.adzuna_base_url).rstrip('/')}/jobs/{args.country}/search/1"
    )

    params = {
        "app_id": (settings.adzuna_app_id.get_secret_value()),
        "app_key": (settings.adzuna_app_key.get_secret_value()),
        "results_per_page": args.limit,
        "what": args.role,
        "where": args.location,
        "max_days_old": 30,
        "content-type": "application/json",
    }

    print(f"Country: {args.country}")
    print(f"Role: {args.role}")
    print(f"Location: {args.location}")

    try:
        with httpx.Client(
            timeout=settings.http_timeout_seconds,
            headers={"Accept": "application/json"},
        ) as client:
            response = client.get(
                endpoint,
                params=params,
            )

            response.raise_for_status()
            payload = response.json()

    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code

        print(f"[FAIL] HTTP status: {status}")

        if status in (401, 403):
            print("Check API credentials or permissions.")
        elif status == 429:
            print("API rate limit reached.")
        elif status == 404:
            print("Check endpoint and country coverage.")
        else:
            print("Jobs API returned an error.")

        return 1

    except httpx.TimeoutException:
        print("[FAIL] Jobs API request timed out.")
        return 1

    except httpx.RequestError:
        print("[FAIL] Network connection error.")
        return 1

    except ValueError:
        print("[FAIL] API returned invalid JSON.")
        return 1

    if not isinstance(payload, dict):
        print("[FAIL] Unexpected response structure.")
        return 1

    jobs = payload.get("results")

    if not isinstance(jobs, list):
        print("[FAIL] Missing or invalid results field.")
        return 1

    print("\n[PASS] API authentication")
    print("[PASS] HTTP response")
    print("[PASS] JSON decoding")

    print(f"\nProvider-reported matches: {payload.get('count', 'Unavailable')}")

    print(f"Retrieved postings: {len(jobs)}")

    if not jobs:
        print(
            "[WARN] API is reachable, but no postings "
            "were returned. Try another role or location."
        )
        return 2

    field_counts = Counter()
    salary_count = 0
    predicted_count = 0
    description_count = 0
    valid_ids = set()

    for job in jobs:
        if not isinstance(job, dict):
            print("[FAIL] Malformed job record.")
            return 1

        field_counts.update(job.keys())

        if job.get("id"):
            valid_ids.add(str(job["id"]))

        if job.get("description"):
            description_count += 1

        has_salary = (
            job.get("salary_min") is not None or job.get("salary_max") is not None
        )

        if has_salary:
            salary_count += 1

        if str(job.get("salary_is_predicted")) == "1":
            predicted_count += 1

    print("\nDATA QUALITY INSPECTION")

    print(f"Unique source IDs: {len(valid_ids)}")
    print(f"Descriptions present: {description_count}")
    print(f"Salary fields present: {salary_count}")
    print(f"Predicted salary flags: {predicted_count}")

    print("\nAVAILABLE API FIELDS")

    for field, count in sorted(field_counts.items()):
        print(f"  {field}: {count}/{len(jobs)}")

    print("\nSAMPLE POSTINGS")

    for index, job in enumerate(jobs[:3], start=1):
        company = job.get("company") or {}
        location = job.get("location") or {}

        print(f"\nPosting {index}")
        print(f"  ID: {job.get('id')}")
        print(f"  Title: {job.get('title')}")
        print(f"  Company: {company.get('display_name')}")
        print(f"  Location: {location.get('display_name')}")
        print(f"  Created: {job.get('created')}")
        print(f"  Salary min: {job.get('salary_min')}")
        print(f"  Salary max: {job.get('salary_max')}")
        print(f"  Salary predicted: {job.get('salary_is_predicted')}")
        print(f"  Description length: {len(job.get('description') or '')}")
        print(f"  Source URL present: {bool(job.get('redirect_url'))}")

    if not valid_ids or not description_count:
        print("\n[FAIL] Insufficient posting metadata for evidence-backed analysis.")
        return 1

    print("\nADZUNA LIVE API SMOKE TEST: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
