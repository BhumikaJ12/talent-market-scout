"""All numbers in the brief are computed HERE, in plain Python.

The LLM never does arithmetic. It only extracts skills and writes sentences.
That is how every number traces back to real postings.
"""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

HOURS_PER_YEAR = 2080

# Spelling variants -> one canonical name (the LLM is also told to normalise).
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js", "nodejs": "Node.js",
    "node.js": "Node.js", "py": "Python", "python3": "Python", "ms excel": "Excel",
    "microsoft excel": "Excel", "excel": "Excel", "powerbi": "Power BI", "power bi": "Power BI",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "k8s": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
}


def canonical(skill: str) -> str:
    key = re.sub(r"\s+", " ", skill.strip().lower())
    return ALIASES.get(key, skill.strip())


def confidence(n: int) -> str:
    """Thresholds (justify these in the write-up):
    High   >= 30 postings: enough for a stable median / ranking.
    Medium 10-29: usable, but one or two odd postings can shift it.
    Low    < 10: directional only.
    """
    return "High" if n >= 30 else "Medium" if n >= 10 else "Low"


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicates by id, then by (title, company, location)."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (p["title"].lower().strip(), p["company"].lower().strip(),
               p["location"].lower().strip())
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def is_relevant(posting: dict, role: str) -> bool:
    """Crude relevance: every meaningful word of the role appears in the title."""
    words = [w for w in re.findall(r"[a-z]+", role.lower()) if len(w) > 2]
    title = posting["title"].lower()
    return bool(words) and all(w in title for w in words)


def annual_salary(p: dict) -> float | None:
    """One number per posting in ANNUAL terms, or None if pay is not disclosed.

    If the midpoint is tiny (< 1000) we assume it is hourly and annualise it.
    """
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [v for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    return mid * HOURS_PER_YEAR if mid < 1000 else mid


def salary_stats(postings: list[dict]) -> dict:
    pay = [s for p in postings if (s := annual_salary(p)) is not None]
    n = len(postings)
    # Adzuna marks salaries it ESTIMATED itself (salary_is_predicted == "1"); those are not
    # employer-stated, so we count them separately and never call them "disclosed".
    flags = [str(p.get("salary_is_predicted")) for p in postings
             if annual_salary(p) is not None]
    predicted = sum(f in ("1", "True", "true") for f in flags)
    stated = sum(f in ("0", "False", "false") for f in flags)
    out = {"postings_with_pay": len(pay),
           "share_disclosing_pay": round(len(pay) / n, 2) if n else 0.0,
           "pay_predicted_by_adzuna": predicted,
           "pay_stated_by_employer": stated,
           # Adzuna did not say either way: we must not call these "stated"
           "pay_source_unknown": len(pay) - predicted - stated}
    if len(pay) >= 4:
        q = statistics.quantiles(pay, n=4)
        out.update(median=round(statistics.median(pay)), p25=round(q[0]), p75=round(q[2]))
    elif pay:
        out.update(median=round(statistics.median(pay)), p25=round(min(pay)),
                   p75=round(max(pay)))
    return out


def top_employers(postings: list[dict], k: int = 5) -> list[tuple[str, int]]:
    c = Counter(p["company"] for p in postings if p["company"])
    return c.most_common(k)


def recency(postings: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            d = datetime.fromisoformat(p["created"].replace("Z", "+00:00"))
            ages.append((now - d).days)
        except Exception:
            continue
    if not ages:
        return {"median_age_days": None, "posted_last_14_days": 0}
    return {"median_age_days": int(statistics.median(ages)),
            "posted_last_14_days": sum(a <= 14 for a in ages)}


def merge_skills(per_posting: dict[str, list[str]], top: int = 10) -> list[tuple[str, int]]:
    """Count each skill ONCE per posting, after merging spelling variants."""
    c: Counter = Counter()
    for skills in per_posting.values():
        c.update({canonical(s) for s in skills if s.strip()})
    return c.most_common(top)


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]