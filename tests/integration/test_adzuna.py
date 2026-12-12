import httpx
import pytest

from talent_scout.config import Settings
from talent_scout.providers.adzuna import (
    AdzunaAuthenticationError,
    AdzunaClient,
    AdzunaRateLimitError,
    AdzunaResponseError,
)
from talent_scout.schemas.retrieval import SearchQuery


def make_settings():
    return Settings(
        adzuna_app_id="test-app",
        adzuna_app_key="test-key",
        http_max_retries=1,
    )


def make_query():
    return SearchQuery(
        title="Data Analyst",
        location="London",
        country_code="gb",
        lookback_days=30,
    )


def test_successful_search():
    def handler(request):
        assert request.url.params["what"] == ("Data Analyst")

        assert request.url.params["where"] == "London"

        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "test-1",
                        "title": "Data Analyst",
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = AdzunaClient(
            make_settings(),
            client=http_client,
        )

        result = client.search(make_query())

    assert result["count"] == 1
    assert len(result["results"]) == 1


def test_authentication_failure():
    def handler(request):
        return httpx.Response(401)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = AdzunaClient(
            make_settings(),
            client=http_client,
        )

        with pytest.raises(AdzunaAuthenticationError):
            client.search(make_query())


def test_rate_limit_retry(monkeypatch):
    monkeypatch.setattr(
        "talent_scout.providers.adzuna.time.sleep",
        lambda _: None,
    )

    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1

        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1"},
            )

        return httpx.Response(
            200,
            json={
                "count": 0,
                "results": [],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = AdzunaClient(
            make_settings(),
            client=http_client,
        )

        result = client.search(make_query())

    assert calls == 2
    assert result["results"] == []


def test_persistent_rate_limit(monkeypatch):
    monkeypatch.setattr(
        "talent_scout.providers.adzuna.time.sleep",
        lambda _: None,
    )

    def handler(request):
        return httpx.Response(429)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = AdzunaClient(
            make_settings(),
            client=http_client,
        )

        with pytest.raises(AdzunaRateLimitError):
            client.search(make_query())


def test_invalid_response_structure():
    def handler(request):
        return httpx.Response(
            200,
            json={"unexpected": "payload"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = AdzunaClient(
            make_settings(),
            client=http_client,
        )

        with pytest.raises(AdzunaResponseError):
            client.search(make_query())
