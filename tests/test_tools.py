"""Tests for the Adzuna @tool wrapper and API error/rate-limit handling."""

from unittest.mock import MagicMock, patch

import httpx

from backend.scout.tools import fetch_adzuna_page


def test_fetch_adzuna_missing_keys(monkeypatch) -> None:
    fake_settings = MagicMock(
        adzuna_app_id="",
        adzuna_app_key="",
        adzuna_timeout_seconds=5.0,
        default_currency="USD",
    )
    monkeypatch.setattr("backend.scout.tools.get_settings", lambda: fake_settings)
    res = fetch_adzuna_page(what="Data Analyst", where="Bangalore", country="in")
    assert res["ok"] is False
    assert "Missing ADZUNA" in res["error"]


def test_fetch_adzuna_rate_limit_429(monkeypatch) -> None:
    fake_settings = MagicMock(
        adzuna_app_id="id",
        adzuna_app_key="key",
        adzuna_timeout_seconds=5.0,
        default_currency="USD",
    )
    monkeypatch.setattr("backend.scout.tools.get_settings", lambda: fake_settings)

    mock_resp = MagicMock(status_code=429)
    with patch("backend.scout.tools.httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.get.return_value = mock_resp
        res = fetch_adzuna_page(what="Data Analyst", where="Bangalore", country="in")

    assert res["ok"] is False
    assert res["status_code"] == 429
    assert "rate limit" in res["error"].lower()


def test_fetch_adzuna_timeout(monkeypatch) -> None:
    fake_settings = MagicMock(
        adzuna_app_id="id",
        adzuna_app_key="key",
        adzuna_timeout_seconds=5.0,
        default_currency="USD",
    )
    monkeypatch.setattr("backend.scout.tools.get_settings", lambda: fake_settings)

    with patch("backend.scout.tools.httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.get.side_effect = httpx.TimeoutException("timed out")
        res = fetch_adzuna_page(what="Data Analyst", where="Bangalore", country="in")

    assert res["ok"] is False
    assert "timed out" in res["error"].lower()


def test_fetch_adzuna_success(monkeypatch) -> None:
    fake_settings = MagicMock(
        adzuna_app_id="id",
        adzuna_app_key="key",
        adzuna_timeout_seconds=5.0,
        default_currency="INR",
    )
    monkeypatch.setattr("backend.scout.tools.get_settings", lambda: fake_settings)

    mock_resp = MagicMock(status_code=200)
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "count": 1,
        "results": [
            {
                "id": "abc123",
                "title": "Data Analyst",
                "company": {"display_name": "Joveo"},
                "location": {"display_name": "Bangalore, Karnataka"},
                "description": "Need SQL and Python experience.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 900000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
                "redirect_url": "https://example.com/job/abc123",
            }
        ],
    }

    with patch("backend.scout.tools.httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.get.return_value = mock_resp
        res = fetch_adzuna_page(what="Data Analyst", where="Bangalore", country="in")

    assert res["ok"] is True
    assert res["count"] == 1
    assert res["results"][0]["company"] == "Joveo"
    assert res["results"][0]["salary_mid_annual"] == 1050000.0


def test_http_status_error_never_leaks_credentials(monkeypatch) -> None:
    fake_settings = MagicMock(
        adzuna_app_id="SECRET_APP_ID_999",
        adzuna_app_key="SECRET_APP_KEY_888",
        adzuna_timeout_seconds=5.0,
        default_currency="USD",
    )
    monkeypatch.setattr("backend.scout.tools.get_settings", lambda: fake_settings)

    req = httpx.Request(
        "GET",
        "https://api.adzuna.com/v1/api/jobs/us/search/1?app_id=SECRET_APP_ID_999&app_key=SECRET_APP_KEY_888&what=Engineer",
    )
    resp = httpx.Response(status_code=503, request=req)
    mock_resp = MagicMock(status_code=503)
    mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Server error 503", request=req, response=resp
    )

    with patch("backend.scout.tools.httpx.Client") as mock_client_cls, patch("backend.scout.tools.time.sleep"):
        mock_client_cls.return_value.__enter__.return_value.get.return_value = mock_resp
        res = fetch_adzuna_page(what="Civil Engineer EIT", where="Texas", country="us")

    assert res["ok"] is False
    assert "503" in res["error"]
    assert "SECRET_APP_ID_999" not in res["error"]
    assert "SECRET_APP_KEY_888" not in res["error"]
    assert "app_key" not in res["error"]
