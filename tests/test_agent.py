"""Offline tests: the LLM and the jobs API are replaced with simple fakes,
so we test OUR graph logic (routing, pause/resume, retries, batching, stats)."""
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from langgraph.types import Command

from scout import graph as graph_mod
from scout import llm as llmmod
from scout import stats, tools
from scout.models import (Brief, Insight, ParsedRequest, PostingSkills,
                          Recommendations, SearchPlan, SkillBatch)


def make_postings(n, title="Data Analyst", pay=True, start=0):
    now = datetime.now(timezone.utc)
    return [{"id": f"id{start + i}", "title": f"{title} {start + i}",
             "company": f"Co{(start + i) % 5}", "location": "Bangalore",
             "salary_min": 800000 + i * 1000 if pay else None,
             "salary_max": 1000000 + i * 1000 if pay else None,
             "created": (now - timedelta(days=i % 20)).isoformat(),
             "description": "Needs Postgres and SQL", "url": "", "country": "in"}
            for i in range(n)]


@pytest.fixture
def fake(monkeypatch):
    """Fake LLM + fake jobs API. `state` lets each test steer behaviour."""
    state = {"ambiguous": False, "pages": [], "skill_calls": 0}

    def structured(schema, prompt, attempts=3):
        if schema is ParsedRequest:
            if state["ambiguous"] and "Clarifying Q&A" not in prompt:
                return ParsedRequest(role="Engineer", location="Texas", country="us",
                                     is_clear=False,
                                     questions=["Which kind of engineer?", "Whole state?"])
            role = "Software Engineer" if state["ambiguous"] else "Data Analyst"
            return ParsedRequest(role=role, location="Bangalore", country="in",
                                 is_clear=True)
        if schema is SearchPlan:
            return SearchPlan(title_variants=["data analyst"], location="Bangalore",
                              country="in", max_days_old=30, target_postings=100)
        if schema is SkillBatch:
            state["skill_calls"] += 1
            ids = [l.split()[1].rstrip(":") for l in prompt.splitlines()
                   if l.startswith("ID ")]
            return SkillBatch(items=[PostingSkills(posting_id=i, skills=["Postgres", "PostgreSQL", "SQL"])
                                     for i in ids])
        if schema is Brief:
            return Brief(summary="s", insights=[
                Insight(finding="Many postings", postings_behind=40),
                Insight(finding="Few pay", postings_behind=3)],
                recommendations=Recommendations(job_title="t", salary_band="b",
                                                lead_skills=["SQL"]),
                hiring_outlook="Competitive", outlook_reason="r")
        raise AssertionError(schema)

    def run_fetch(plan):
        state["pages"].append(plan["max_days_old"])
        return state["next"](len(state["pages"])), []

    monkeypatch.setattr(llmmod, "structured", structured)
    monkeypatch.setattr(tools, "run_fetch", run_fetch)
    state["next"] = lambda attempt: make_postings(50)
    return state


def run(request):
    g = graph_mod.build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return g, cfg, g.invoke({"request": request, "run_notes": []}, cfg)


def test_clear_request_skips_pause(fake):
    _, _, res = run("Data Analyst, Bangalore")
    assert "__interrupt__" not in res
    assert res["brief"]["hiring_outlook"] == "Competitive"


def test_ambiguous_request_pauses_then_resumes_on_same_thread(fake):
    fake["ambiguous"] = True
    fake["next"] = lambda a: make_postings(50, title="Software Engineer")
    g, cfg, res = run("Engineer, Texas")
    assert "__interrupt__" in res                       # paused
    assert res["__interrupt__"][0].value["questions"] == [
        "Which kind of engineer?", "Whole state?"]
    res = g.invoke(Command(resume=["Software", "Whole state"]), cfg)
    assert "__interrupt__" not in res                   # finished
    assert any("Asked:" in n for n in res["brief"]["run_notes"])


def test_confidence_is_set_by_code_thresholds(fake):
    _, _, res = run("Data Analyst, Bangalore")
    conf = {i["finding"]: i["confidence"] for i in res["brief"]["insights"]}
    assert conf == {"Many postings": "High", "Few pay": "Low"}


def test_retry_loop_stops_after_two_broadenings(fake):
    fake["next"] = lambda attempt: make_postings(3, start=attempt * 10)  # always too few
    _, _, res = run("Data Analyst, Bangalore")
    assert fake["pages"] == [30, 60, 90]                # 1 fetch + 2 retries, widening
    assert any("directional" in n for n in res["brief"]["run_notes"])


def test_retry_stops_early_when_enough_postings(fake):
    fake["next"] = lambda attempt: make_postings(5) if attempt == 1 else make_postings(40, start=100)
    _, _, res = run("Data Analyst, Bangalore")
    assert len(fake["pages"]) == 2


def test_api_total_failure_gives_honest_brief(fake):
    fake["next"] = lambda attempt: []
    _, _, res = run("Data Analyst, Bangalore")
    assert "No relevant job postings" in res["brief"]["summary"]


def test_over_200_postings_are_batched(fake):
    fake["next"] = lambda a: make_postings(250)
    run("Data Analyst, Bangalore")
    assert fake["skill_calls"] == 7                     # ceil(250 / 40)


# ---------- pure stats tests (no graph) ----------
def test_skill_variants_merged_and_counted_once_per_posting():
    per = {"a": ["Postgres", "PostgreSQL", "SQL"], "b": ["postgresql"], "c": ["SQL"]}
    assert dict(stats.merge_skills(per)) == {"PostgreSQL": 2, "SQL": 2}


def test_hourly_pay_is_annualised_and_missing_pay_is_ignored():
    ps = [{"salary_min": 20, "salary_max": 30}, {"salary_min": None, "salary_max": None},
          {"salary_min": 100000, "salary_max": 120000}]
    assert stats.annual_salary(ps[0]) == 25 * 2080
    assert stats.annual_salary(ps[1]) is None
    s = stats.salary_stats(ps)
    assert s["postings_with_pay"] == 2 and s["share_disclosing_pay"] == 0.67


def test_dedupe_by_id_and_by_title_company_location():
    a = make_postings(1)[0]
    b = dict(a, id="other")        # same job, new id
    assert len(stats.dedupe([a, a, b])) == 1


# ---------- API budget + cache ----------
def test_cache_makes_repeat_search_free_and_budget_is_enforced(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setenv("ADZUNA_MAX_CALLS", "1")
    hits = []

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"results": [{"id": 1, "title": "Data Analyst"}]}

    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: hits.append(1) or R())
    tools.reset_call_counter()
    args = {"what": "data analyst", "where": "Bangalore", "country": "in"}
    assert len(tools.search_jobs.invoke(args)) == 1
    assert len(tools.search_jobs.invoke(args)) == 1      # served from cache
    assert len(hits) == 1
    with pytest.raises(RuntimeError, match="budget"):
        tools.search_jobs.invoke(dict(args, what="different search"))


def test_skill_insight_confidence_uses_the_skills_own_count(fake, monkeypatch):
    # 50 relevant postings, but "PostgreSQL" appears in all, "SQL" too; force a rare skill
    orig = fake  # fixture state
    def structured_rare(schema, prompt, attempts=3):
        if schema is SkillBatch:
            ids = [l.split()[1].rstrip(":") for l in prompt.splitlines() if l.startswith("ID ")]
            return SkillBatch(items=[PostingSkills(posting_id=i, skills=["Rust"] if n < 4 else ["SQL"])
                                     for n, i in enumerate(ids)])
        if schema is Brief:
            return Brief(summary="s", insights=[Insight(finding="Demand led by Rust", postings_behind=50)],
                         recommendations=Recommendations(job_title="t", salary_band="b", lead_skills=[]),
                         hiring_outlook="Competitive", outlook_reason="r")
        return real(schema, prompt, attempts)
    real = llmmod.structured
    monkeypatch.setattr(llmmod, "structured", structured_rare)
    _, _, res = run("Data Analyst, Bangalore")
    ins = res["brief"]["insights"][0]
    assert ins["postings_behind"] == 4 and ins["confidence"] == "Low"


def test_quota_error_fails_fast_without_retrying(monkeypatch):
    calls = []

    class Boom:
        def with_structured_output(self, schema):
            return self
        def invoke(self, prompt):
            calls.append(1)
            raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

    monkeypatch.setattr(llmmod, "get_llm", lambda: Boom())
    with pytest.raises(RuntimeError, match="quota"):
        llmmod.structured(ParsedRequest, "x")
    assert len(calls) == 1          # no wasted retries


def test_predicted_salaries_are_counted_separately():
    ps = [{"salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "1"},
          {"salary_min": 90000, "salary_max": 110000, "salary_is_predicted": "0"},
          {"salary_min": None, "salary_max": None, "salary_is_predicted": "0"}]
    s = stats.salary_stats(ps)
    assert s["pay_predicted_by_adzuna"] == 1 and s["pay_stated_by_employer"] == 1
    unknown = stats.salary_stats([{"salary_min": 5, "salary_max": 5000}])
    assert unknown["pay_source_unknown"] == 1 and unknown["pay_stated_by_employer"] == 0


def test_short_skill_names_do_not_match_inside_ordinary_words(fake, monkeypatch):
    real = llmmod.structured

    def s(schema, prompt, attempts=3):
        if schema is SkillBatch:
            ids = [l.split()[1].rstrip(":") for l in prompt.splitlines() if l.startswith("ID ")]
            return SkillBatch(items=[PostingSkills(posting_id=i, skills=["R"] if n == 0 else ["SQL"])
                                     for n, i in enumerate(ids)])
        if schema is Brief:
            return Brief(summary="s", insights=[Insight(finding="Demand is high for the year",
                                                        postings_behind=48)],
                         recommendations=Recommendations(job_title="t", salary_band="b", lead_skills=[]),
                         hiring_outlook="Competitive", outlook_reason="r")
        return real(schema, prompt, attempts)

    monkeypatch.setattr(llmmod, "structured", s)
    _, _, res = run("Data Analyst, Bangalore")
    ins = res["brief"]["insights"][0]
    assert ins["postings_behind"] == 48 and ins["confidence"] == "High"


def test_mentions_matches_whole_terms_only():
    assert graph_mod._mentions("C++", "skills like C++ and Java")
    assert not graph_mod._mentions("Java", "JavaScript is common")
    assert not graph_mod._mentions("SQL", "PostgreSQL is common")
    assert not graph_mod._mentions("R", "pay per year")


def _pay_brief(real):
    def s(schema, prompt, attempts=3):
        if schema is Brief:
            return Brief(summary="s", insights=[Insight(finding="Median salary is 100,000 per year",
                                                        postings_behind=50)],
                         recommendations=Recommendations(job_title="t", salary_band="b", lead_skills=[]),
                         hiring_outlook="Competitive", outlook_reason="r")
        return real(schema, prompt, attempts)
    return s


def test_pay_confidence_counts_only_employer_stated_pay(fake, monkeypatch):
    real = llmmod.structured
    monkeypatch.setattr(llmmod, "structured", _pay_brief(real))
    # 50 postings with pay: 10 employer-stated ("0"), 40 Adzuna estimates ("1")
    fake["next"] = lambda a: [dict(p, salary_is_predicted="0" if i < 10 else "1")
                              for i, p in enumerate(make_postings(50))]
    _, _, res = run("Data Analyst, Bangalore")
    ins = res["brief"]["insights"][0]
    assert ins["postings_behind"] == 10 and ins["confidence"] == "Medium"


def test_pay_confidence_high_when_most_pay_is_employer_stated(fake, monkeypatch):
    real = llmmod.structured
    monkeypatch.setattr(llmmod, "structured", _pay_brief(real))
    fake["next"] = lambda a: [dict(p, salary_is_predicted="0") for p in make_postings(50)]
    _, _, res = run("Data Analyst, Bangalore")
    assert res["brief"]["insights"][0]["confidence"] == "High"