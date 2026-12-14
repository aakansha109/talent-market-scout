"""LangChain @tool for Adzuna Jobs API, salary normalization, and deduplication."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from langchain_core.tools import tool

from backend.scout.config import get_settings
from backend.scout.schemas import JobPosting

logger = logging.getLogger(__name__)

# Adzuna native currency by 2-letter country code
COUNTRY_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "uk": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "nz": "NZD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "pl": "PLN",
    "br": "BRL",
    "mx": "MXN",
    "za": "ZAR",
    "ch": "CHF",
}

# Approximate static FX rates relative to USD for cross-currency normalization fallback.
# Documented in run_notes.assumptions whenever applied.
FX_RATES_AS_OF = "2026-12-13"
USD_FX_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 85.0,
    "GBP": 0.79,
    "EUR": 0.95,
    "CAD": 1.41,
    "AUD": 1.56,
    "SGD": 1.35,
    "NZD": 1.71,
    "CHF": 0.89,
    "PLN": 4.08,
    "BRL": 5.95,
    "MXN": 20.2,
    "ZAR": 18.1,
}

SUPPORTED_CURRENCIES: set[str] = set(USD_FX_RATES.keys())

COUNTRY_NAME_ALIASES: dict[str, str] = {
    "india": "in",
    "united states": "us",
    "usa": "us",
    "u.s.": "us",
    "u.s.a.": "us",
    "united kingdom": "gb",
    "uk": "gb",
    "great britain": "gb",
    "canada": "ca",
    "australia": "au",
    "singapore": "sg",
    "new zealand": "nz",
    "germany": "de",
    "france": "fr",
    "netherlands": "nl",
    "spain": "es",
    "italy": "it",
    "austria": "at",
    "belgium": "be",
    "poland": "pl",
    "brazil": "br",
    "mexico": "mx",
    "south africa": "za",
    "switzerland": "ch",
}


def normalize_country_code(raw_country: str | None, default: str = "us") -> str:
    """Normalize an LLM-supplied country code or name into a valid Adzuna 2-letter code."""
    if not raw_country:
        return default
    cleaned = raw_country.strip().lower()
    if cleaned in COUNTRY_NAME_ALIASES:
        return COUNTRY_NAME_ALIASES[cleaned]
    if cleaned in COUNTRY_CURRENCY:
        return "gb" if cleaned == "uk" else cleaned
    return default

HOURLY_PATTERN = re.compile(r"(/hr|/hour|\bper hour\b|\bhourly\b)", re.IGNORECASE)
MONTHLY_PATTERN = re.compile(r"(/mo|/month|\bper month\b|\bmonthly\b|\bp\.m\.\b)", re.IGNORECASE)
SECRET_QUERY_PATTERN = re.compile(
    r"([?&](?:app_id|app_key|api_key|key|token)=)[^&\s'\"]+",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Strip query-string credentials and secret tokens from any error or log text."""
    return SECRET_QUERY_PATTERN.sub(r"\1[REDACTED]", text)


def convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    """Convert amount from source currency to target currency using documented reference rates."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount, False
    if src not in USD_FX_RATES or dst not in USD_FX_RATES:
        return amount, False
    usd_val = amount / USD_FX_RATES[src]
    return round(usd_val * USD_FX_RATES[dst], 2), True


def normalize_salary_to_annual(
    salary_min: float | None,
    salary_max: float | None,
    source_currency: str,
    target_currency: str,
    title: str = "",
    description: str = "",
) -> tuple[float | None, float | None, float | None, Literal["annual", "monthly", "hourly", "unknown"], bool]:
    """Normalize raw salary numbers into annual figures in `target_currency`.

    Returns: (min_annual, max_annual, mid_annual, detected_period, fx_converted)
    """
    if salary_min is None and salary_max is None:
        return None, None, None, "unknown", False

    # Filter out obviously bogus zero/negative salaries
    smin = float(salary_min) if salary_min is not None and salary_min > 0 else None
    smax = float(salary_max) if salary_max is not None and salary_max > 0 else None
    if smin is None and smax is None:
        return None, None, None, "unknown", False
    if smin is None:
        smin = smax
    if smax is None:
        smax = smin
    assert smin is not None and smax is not None
    if smin > smax:
        smin, smax = smax, smin

    ref = (smin + smax) / 2.0
    text_sample = f"{title} {description[:500]}"
    src = source_currency.upper()

    period: Literal["annual", "monthly", "hourly", "unknown"] = "annual"
    multiplier = 1.0

    # Heuristic + explicit text checks per currency scale
    if HOURLY_PATTERN.search(text_sample) and ref < 5000:
        period = "hourly"
        multiplier = 2080.0
    elif src == "INR":
        if ref < 2000:
            period = "hourly"
            multiplier = 2080.0
        elif ref < 120000 and MONTHLY_PATTERN.search(text_sample):
            period = "monthly"
            multiplier = 12.0
        elif ref < 80000:
            # In India, Adzuna values below ₹80k are almost always monthly salaries
            period = "monthly"
            multiplier = 12.0
        else:
            period = "annual"
    else:
        # USD / GBP / EUR / CAD / AUD / SGD
        if ref < 300:
            period = "hourly"
            multiplier = 2080.0
        elif ref < 15000:
            period = "monthly"
            multiplier = 12.0
        else:
            period = "annual"

    min_ann = smin * multiplier
    max_ann = smax * multiplier
    min_conv, fx1 = convert_currency(min_ann, src, target_currency)
    max_conv, fx2 = convert_currency(max_ann, src, target_currency)
    mid_conv = round((min_conv + max_conv) / 2.0, 2)
    return round(min_conv, 2), round(max_conv, 2), mid_conv, period, (fx1 or fx2)


def compute_days_old(created_iso: str | None) -> int | None:
    """Compute integer days since posting creation timestamp."""
    if not created_iso:
        return None
    try:
        dt = datetime.fromisoformat(created_iso.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        delta = now - dt
        return max(0, delta.days)
    except Exception:  # noqa: BLE001
        return None


def parse_adzuna_result(
    raw: dict[str, Any],
    country_code: str,
    target_currency: str,
    source_query: str,
) -> JobPosting:
    """Convert a raw Adzuna JSON posting dict into a canonical JobPosting."""
    posting_id = str(raw.get("id") or "")
    title = str(raw.get("title") or "Untitled Role").strip()
    company_obj = raw.get("company") or {}
    company = str(company_obj.get("display_name") or "Undisclosed Employer").strip()
    loc_obj = raw.get("location") or {}
    location = str(loc_obj.get("display_name") or "").strip()
    description = str(raw.get("description") or "").strip()
    created_at = raw.get("created")
    days_old = compute_days_old(created_at)

    smin_raw = raw.get("salary_min")
    smax_raw = raw.get("salary_max")
    salary_is_predicted = str(raw.get("salary_is_predicted", "0")) == "1"

    src_currency = COUNTRY_CURRENCY.get(country_code.lower(), "USD")
    min_ann, max_ann, mid_ann, period, fx_converted = normalize_salary_to_annual(
        salary_min=float(smin_raw) if smin_raw is not None else None,
        salary_max=float(smax_raw) if smax_raw is not None else None,
        source_currency=src_currency,
        target_currency=target_currency,
        title=title,
        description=description,
    )

    cat_obj = raw.get("category") or {}
    category = cat_obj.get("label")
    stable_hash = hashlib.sha256(f"{title}|{company}|{location}".encode("utf-8")).hexdigest()[:12]

    return JobPosting(
        posting_id=posting_id or f"gen-{stable_hash}",
        title=title,
        company=company,
        location=location,
        description=description,
        created_at=created_at,
        days_old=days_old,
        salary_min_raw=float(smin_raw) if smin_raw is not None else None,
        salary_max_raw=float(smax_raw) if smax_raw is not None else None,
        salary_is_predicted=salary_is_predicted,
        salary_currency=src_currency,
        salary_min_annual=min_ann,
        salary_max_annual=max_ann,
        salary_mid_annual=mid_ann,
        salary_period_detected=period,
        redirect_url=raw.get("redirect_url"),
        category=category,
        contract_time=raw.get("contract_time"),
        source_query=source_query,
        fx_converted=fx_converted,
    )


def deduplicate_postings(postings: list[JobPosting]) -> tuple[list[JobPosting], int]:
    """Deduplicate postings by posting_id and normalized (title, company, location) fingerprint."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []
    removed = 0

    for p in postings:
        norm_title = re.sub(r"\s+", " ", p.title.lower()).strip()
        norm_company = re.sub(r"\s+", " ", p.company.lower()).strip()
        norm_loc = re.sub(r"\s+", " ", p.location.lower()).strip()
        fp = (norm_title, norm_company, norm_loc)

        if p.posting_id in seen_ids or fp in seen_fingerprints:
            removed += 1
            continue
        seen_ids.add(p.posting_id)
        seen_fingerprints.add(fp)
        unique.append(p)

    return unique, removed


def fetch_adzuna_page(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
    target_currency: str | None = None,
) -> dict[str, Any]:
    """Call Adzuna Jobs Search REST API with graceful timeout and rate-limit handling."""
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment (.env).",
            "count": 0,
            "results": [],
        }

    cc = country.lower().strip()
    if cc == "uk":
        cc = "gb"
    out_currency = (target_currency or COUNTRY_CURRENCY.get(cc, settings.default_currency)).upper()

    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{max(1, page)}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": min(max(1, results_per_page), 50),
        "what": what,
        "max_days_old": max(1, max_days_old),
        "content-type": "application/json",
    }
    if where and where.strip():
        params["where"] = where.strip()

    try:
        with httpx.Client(timeout=settings.adzuna_timeout_seconds) as client:
            resp = client.get(url, params=params)
            if resp.status_code in (429, 503):
                # Short single backoff retry for transient rate limits / 503s
                time.sleep(1.0)
                resp = client.get(url, params=params)
            if resp.status_code == 429:
                return {
                    "ok": False,
                    "error": "Adzuna API rate limit exceeded (HTTP 429). Try again shortly or reduce pages.",
                    "status_code": 429,
                    "count": 0,
                    "results": [],
                }
            if resp.status_code in (401, 403):
                return {
                    "ok": False,
                    "error": f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID/KEY.",
                    "status_code": resp.status_code,
                    "count": 0,
                    "results": [],
                }
            resp.raise_for_status()
            payload = resp.json()
    except httpx.TimeoutException:
        return {
            "ok": False,
            "error": f"Adzuna API timed out after {settings.adzuna_timeout_seconds}s for query '{what}'.",
            "count": 0,
            "results": [],
        }
    except httpx.HTTPStatusError as exc:
        # Never format full httpx exception strings (they include request URL with app_id/app_key)
        status = exc.response.status_code if exc.response is not None else "unknown"
        return {
            "ok": False,
            "error": f"Adzuna API returned HTTP {status} for query '{what}'.",
            "status_code": status,
            "count": 0,
            "results": [],
        }
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "error": f"Adzuna network error ({type(exc).__name__}) for query '{what}'.",
            "count": 0,
            "results": [],
        }
    except ValueError:
        return {
            "ok": False,
            "error": f"Adzuna returned malformed JSON for query '{what}'.",
            "count": 0,
            "results": [],
        }

    raw_items = payload.get("results") or []
    parsed = [
        parse_adzuna_result(item, country_code=cc, target_currency=out_currency, source_query=what).model_dump()
        for item in raw_items
    ]
    return {
        "ok": True,
        "error": None,
        "total_available": payload.get("count", len(parsed)),
        "count": len(parsed),
        "country": cc,
        "query": what,
        "where": where,
        "page": page,
        "results": parsed,
    }


@tool("search_adzuna_jobs")
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
    target_currency: str | None = None,
) -> dict[str, Any]:
    """Search real live job postings using the Adzuna Jobs API.

    Args:
        what: Clean job title or keywords (e.g. 'Data Analyst', 'Backend Engineer').
        where: City, metro, or region name (e.g. 'Bangalore', 'Austin, Texas'). Leave empty for nationwide.
        country: Two-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', 'sg', 'de').
        page: 1-based result page index.
        results_per_page: Number of postings per page (1-50).
        max_days_old: Maximum age of postings in days (e.g. 30, 60, 90).
        target_currency: Optional ISO currency code to normalize salaries into.
    """
    return fetch_adzuna_page(
        what=what,
        where=where,
        country=country,
        page=page,
        results_per_page=results_per_page,
        max_days_old=max_days_old,
        target_currency=target_currency,
    )
