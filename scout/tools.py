"""The jobs API, exposed to the LLM as a LangChain @tool.

The model decides *how* to call it (which title, how many pages). Our code
only executes the calls and handles failures (rate limits, timeouts).

API-call budget: Adzuna's trial gives few calls, so we
  1. cache every response on disk (.cache/adzuna) - repeat searches cost 0 calls
  2. stop after ADZUNA_MAX_CALLS real calls per run (default 6)
"""
import hashlib
import json
import os
import time
from pathlib import Path

import requests
from langchain_core.tools import tool

from scout import llm as llmmod

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
COUNTRY_CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD",
                    "de": "EUR", "fr": "EUR", "sg": "SGD", "nl": "EUR", "it": "EUR"}
CACHE_DIR = Path(os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna"))

_real_calls = 0  # real (non-cached) API calls in the current run


def reset_call_counter() -> None:
    global _real_calls
    _real_calls = 0


def _cache_path(url: str, params: dict) -> Path:
    safe = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}  # no secrets
    key = hashlib.sha256(json.dumps([url, safe], sort_keys=True).encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _get_with_retry(url: str, params: dict, attempts: int = 3) -> dict:
    """GET with disk cache, call budget, and exponential backoff for 429/5xx/timeouts."""
    global _real_calls
    path = _cache_path(url, params)
    if path.exists() and not os.getenv("ADZUNA_NO_CACHE"):
        return json.loads(path.read_text())
    max_calls = int(os.getenv("ADZUNA_MAX_CALLS", "6"))
    delay = 1.0
    last_err = None
    for _ in range(attempts):
        if _real_calls >= max_calls:
            raise RuntimeError(f"API call budget reached ({max_calls} real calls this run)")
        _real_calls += 1
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            return data
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Jobs API failed after {attempts} attempts: {last_err}")


@tool
def search_jobs(what: str, where: str, country: str = "us",
                max_days_old: int = 30, pages: int = 1) -> list[dict]:
    """Search real job postings on Adzuna.

    Args:
        what: job title keywords, e.g. 'data analyst'
        where: location text, e.g. 'Bangalore' or 'Texas'
        country: lowercase Adzuna country code (in, us, gb, au, ca, de, fr, sg)
        max_days_old: only postings newer than this many days
        pages: number of result pages to fetch (50 postings per page, max 5)
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise RuntimeError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in your .env file")
    out: list[dict] = []
    for page in range(1, max(1, min(pages, 5)) + 1):
        data = _get_with_retry(
            ADZUNA_URL.format(country=country, page=page),
            {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
             "what": what, "where": where, "max_days_old": max_days_old,
             "content-type": "application/json"},
        )
        results = data.get("results", [])
        for j in results:
            out.append({
                "id": str(j.get("id")),
                "title": j.get("title", ""),
                "company": (j.get("company") or {}).get("display_name", ""),
                "location": (j.get("location") or {}).get("display_name", ""),
                "salary_min": j.get("salary_min"),
                "salary_max": j.get("salary_max"),
                "salary_is_predicted": str(j.get("salary_is_predicted", "")),
                "created": j.get("created", ""),
                "description": (j.get("description") or "")[:800],
                "url": j.get("redirect_url", ""),
                "country": country,
            })
        if len(results) < 50:  # no more pages
            break
    return out


def run_fetch(plan: dict) -> tuple[list[dict], list[str]]:
    """Let the model choose tool calls from the plan, then execute them.

    Returns (postings, error_messages). Errors never crash the run.
    """
    reset_call_counter()
    errors: list[str] = []
    postings: list[dict] = []
    prompt = (
        "Use the search_jobs tool to collect job postings for this plan. "
        "Make one call per title variant, at most 2 variants, pages=1.\n" + str(plan)
    )
    calls = []
    try:
        msg = llmmod.get_llm().bind_tools([search_jobs]).invoke(prompt)
        calls = [c["args"] for c in (msg.tool_calls or [])][:2]
    except Exception as e:  # model failed -> fall back to the plan itself
        errors.append(f"Model tool-calling failed ({e}); used the plan directly.")
    if not calls:  # fallback: deterministic calls
        calls = [{"what": t, "where": plan["location"], "country": plan["country"],
                  "max_days_old": plan["max_days_old"], "pages": 1}
                 for t in plan["title_variants"][:2]]
    for args in calls:
        try:
            postings += search_jobs.invoke(args)
        except Exception as e:
            errors.append(f"search_jobs({args.get('what')!r}) failed: {e}")
    return postings, errors