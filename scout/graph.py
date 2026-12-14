"""The LangGraph agent: state + nodes + routing + pause.

Read this file top to bottom. The flow is:

  START -> intake --clear?--> plan_search -> fetch --enough?--> analyse -> write_brief -> END
              |                                |
              +--no--> ask_user (PAUSE)        +--too few--> broaden -> fetch (max 2 times)
                          |
                          +--(answers)--> intake
"""
import operator
import re
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from scout import llm as llmmod
from scout import stats, tools
from scout.models import Brief, ParsedRequest, SearchPlan, SkillBatch

MIN_POSTINGS = 15      # fewer relevant postings than this -> broaden the search
MAX_RETRIES = 2        # spec: broaden at most twice
SKILL_BATCH_SIZE = 40  # postings per LLM call when extracting skills
BATCH_THRESHOLD = 200  # spec: batch when there are more than 200 postings


# --------------------------------------------------------------------------
# 1. STATE: the shared "notebook" every node reads from and writes to.
#    Each node returns only the keys it changes; LangGraph merges them in.
#    run_notes uses a reducer (operator.add) so notes APPEND instead of
#    being overwritten.
# --------------------------------------------------------------------------
class ScoutState(TypedDict, total=False):
    request: str                 # raw text from the user
    role: str
    location: str
    country: str
    seniority: str
    remote: str
    currency: str
    clear: bool                  # decision 1: is the request clear?
    questions: list[str]         # clarifying questions shown to the user
    answers: list[str]           # the user's answers (filled after resume)
    asked: bool                  # we only pause once, to avoid endless loops
    plan: dict                   # the SearchPlan as a dict
    postings: list[dict]         # deduplicated postings so far
    retries: int                 # how many times we broadened
    facts: dict                  # numbers computed in code (stats.py)
    brief: dict                  # final structured brief (JSON)
    markdown: str                # final readable brief
    run_notes: Annotated[list[str], operator.add]


# --------------------------------------------------------------------------
# 2. NODES: each is a plain function: state in -> dict of updates out.
# --------------------------------------------------------------------------
def intake(state: ScoutState) -> dict:
    """Understand the request. Decide whether it is clear enough to search."""
    qa = ""
    if state.get("answers"):
        qa = "\nClarifying Q&A so far:\n" + "\n".join(
            f"Q: {q}\nA: {a}" for q, a in zip(state["questions"], state["answers"]))
    p: ParsedRequest = llmmod.structured(
        ParsedRequest,
        "Parse this hiring request. Mark is_clear=false ONLY if the role or location is "
        "too ambiguous to search (e.g. 'Engineer' could be software/civil/mechanical; "
        "'Texas' could be the whole state or one city). Ask at most 3 questions.\n"
        f"Request: {state['request']}{qa}",
    )
    clear = p.is_clear
    notes: list[str] = []
    if state.get("asked") and not clear:
        # Already asked once; do not loop forever. Continue with assumptions.
        clear = True
        notes.append("Answers were still vague; continued with best-guess assumptions "
                     f"(role='{p.role}', location='{p.location}').")
    return {"role": p.role, "location": p.location, "country": p.country or "us",
            "seniority": p.seniority, "remote": p.remote, "currency": p.currency,
            "clear": clear, "questions": p.questions[:3] if not clear else
            state.get("questions", []), "run_notes": notes}


def ask_user(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP. interrupt() freezes the graph here and hands the
    questions to the caller. The checkpointer saves the state. When the caller
    invokes Command(resume=answers), execution continues from this exact point
    and interrupt() RETURNS the answers.
    """
    answers = interrupt({"questions": state["questions"]})
    notes = [f"Asked: {q} -> Answered: {a}"
             for q, a in zip(state["questions"], answers)]
    return {"answers": list(answers), "asked": True, "run_notes": notes}


def plan_search(state: ScoutState) -> dict:
    plan: SearchPlan = llmmod.structured(
        SearchPlan,
        f"Plan a job-postings search. Role: {state['role']}. Location: {state['location']}. "
        f"Country code: {state['country']}. Seniority: {state.get('seniority') or 'any'}. "
        "Give 2-4 title variants, max_days_old (30 is typical), target_postings (100-300).",
    )
    return {"plan": plan.model_dump(), "retries": 0, "postings": []}


def fetch(state: ScoutState) -> dict:
    """Call the jobs tool (the model chooses the calls) and merge + dedupe."""
    new, errors = tools.run_fetch(state["plan"])
    merged = stats.dedupe(state.get("postings", []) + new)
    return {"postings": merged,
            "run_notes": [f"Fetch attempt {state.get('retries', 0) + 1}: "
                          f"{len(new)} returned, {len(merged)} unique so far."] + errors}


def broaden(state: ScoutState) -> dict:
    """Relax the plan in code (deterministic, easy to explain)."""
    plan = dict(state["plan"])
    plan["max_days_old"] = min(plan["max_days_old"] * 2, 90)
    base = state["role"]
    if base and base not in plan["title_variants"]:
        plan["title_variants"] = plan["title_variants"] + [base]
    return {"plan": plan, "retries": state.get("retries", 0) + 1,
            "run_notes": [f"Too few postings; broadened search to {plan['max_days_old']} "
                          f"days (retry {state.get('retries', 0) + 1}/{MAX_RETRIES})."]}


def analyse(state: ScoutState) -> dict:
    """Compute numbers in code; use the LLM only to extract skills (in batches)."""
    all_postings = state["postings"]
    relevant = [p for p in all_postings if stats.is_relevant(p, state["role"])]
    notes = [f"{len(relevant)} of {len(all_postings)} postings were relevant to "
             f"'{state['role']}' (title match)."]
    skills: dict[str, list[str]] = {}
    size = SKILL_BATCH_SIZE if len(relevant) > BATCH_THRESHOLD else max(len(relevant), 1)
    for chunk in stats.batches(relevant, size):
        try:
            result: SkillBatch = llmmod.structured(
                SkillBatch,
                "For each posting list its required technical skills. Use canonical names "
                "(PostgreSQL not Postgres, JavaScript not JS). Return one item per posting.\n"
                + "\n\n".join(f"ID {p['id']}: {p['title']}\n{p['description']}"
                              for p in chunk))
            for item in result.items:
                skills[item.posting_id] = item.skills
        except Exception as e:  # one bad batch must not kill the run
            notes.append(f"Skill extraction failed for a batch of {len(chunk)}: {e}")
    sal = stats.salary_stats(relevant)
    facts = {
        "relevant_postings": len(relevant),
        "total_unique_postings": len(all_postings),
        "salary": sal,
        "top_employers": stats.top_employers(relevant),
        "recency": stats.recency(relevant),
        "top_skills": stats.merge_skills(skills),
        "postings_with_skills": len(skills),
        "currency": state.get("currency") or tools.COUNTRY_CURRENCY.get(
            state.get("country", ""), "local currency"),
    }
    return {"facts": facts, "run_notes": notes}


def _mentions(name: str, text: str) -> bool:
    """True only if `name` appears as a whole term (so 'R' does not match 'per',
    'Java' does not match 'JavaScript', 'SQL' does not match 'PostgreSQL')."""
    if not name:
        return False
    pattern = r"(?<![A-Za-z0-9+#])" + re.escape(name) + r"(?![A-Za-z0-9+#])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def write_brief(state: ScoutState) -> dict:
    facts, n = state["facts"], state["facts"]["relevant_postings"]
    notes = list(state.get("run_notes", []))
    if n == 0:  # graceful failure: say so honestly instead of inventing a brief
        brief = Brief.model_validate({
            "summary": "No relevant job postings could be retrieved, so no market "
                       "conclusions can be drawn.",
            "insights": [], "recommendations": {"job_title": state.get("role", ""),
                                                "salary_band": "Unknown", "lead_skills": []},
            "hiring_outlook": "Competitive",
            "outlook_reason": "Insufficient data; defaulted to Competitive.",
            "run_notes": notes + ["No postings found after retries or the API failed."]})
        return {"brief": brief.model_dump(), "markdown": to_markdown(brief)}
    draft: Brief = llmmod.structured(
        Brief,
        "Write a market brief for a client using ONLY the facts below (computed from real "
        "postings). Never invent or recompute numbers; copy them exactly.\n"
        "Write EXACTLY these four insights, in this order:\n"
        "1. DEMAND: state relevant_postings, how many were posted in the last 14 days, and "
        "the median posting age. postings_behind = relevant_postings.\n"
        "2. COMPENSATION: state the median and the middle 50% range (p25 to p75) in the "
        "given currency per year, and the share of postings that include pay. Describe "
        "the pay source ONLY from the facts: say 'employer-stated' only for "
        "pay_stated_by_employer, 'Adzuna estimates' for pay_predicted_by_adzuna, and "
        "'source not specified' for pay_source_unknown. Never describe pay as "
        "'transparent' or 'complete'. postings_behind = postings_with_pay.\n"
        "3. SKILLS: name ONLY the top 3 skills with their counts from top_skills, and say "
        "counts are low if they are small relative to relevant_postings. postings_behind = "
        "the count of the least-frequent skill you name.\n"
        "4. EMPLOYERS: name ONLY the top 3 employers with their counts. postings_behind = "
        "the smallest count you name.\n"
        "Summary: 2-3 sentences on demand, pay and skills for this role and location. "
        "Describe skills as 'most often seen in the available posting snippets' and do not "
        "call them requirements of the whole market. "
        "Format numbers with thousands separators (130,006) and write shares as "
        "percentages (0.1 becomes 10%). "
        "Recommendations: job_title, salary_band (p25-p75 with currency), lead_skills.\n"
        "Hiring outlook, exactly one: Favourable = plenty of talent relative to demand; "
        "Competitive = many employers chasing the same profile, pay and ad quality matter; "
        "Hard to fill = scarce talent or high demand, long time-to-hire or premium pay. "
        "We have demand-side data only (no count of candidates), so base the choice on "
        "posting volume, recency and employer count, and say in one line that supply was "
        "not measured. Do not use pay disclosure as a reason for the outlook.\n"
        f"Role: {state['role']} | Location: {state['location']}\nFacts: {facts}")
    skill_counts = {name: cnt for name, cnt in facts.get("top_skills", [])}
    for ins in draft.insights:
        # If an insight cites specific skills, its evidence is the WEAKEST cited skill's
        # own count (not the total number of postings). Computed in code, not by the LLM.
        cited = [c for s, c in skill_counts.items() if _mentions(s, ins.finding)]
        cited += [c for e, c in facts.get("top_employers", []) if _mentions(e, ins.finding)]
        if cited:
            ins.postings_behind = min(cited)
        # Pay insights: only EMPLOYER-STATED pay counts as evidence. Adzuna's own estimates
        # (or pay of unknown source) are not what employers actually offered.
        if re.search(r"\b(salary|salaries|pay|compensation)\b", ins.finding, re.IGNORECASE):
            stated = facts.get("salary", {}).get("pay_stated_by_employer", 0)
            ins.postings_behind = min(ins.postings_behind, stated)
        # confidence is set by OUR thresholds, not the LLM
        ins.confidence = stats.confidence(ins.postings_behind)
    if state.get("retries", 0) >= MAX_RETRIES and n < MIN_POSTINGS:
        notes.append(f"Only {n} relevant postings after {MAX_RETRIES} retries; "
                     "conclusions are directional.")
    draft.run_notes = notes
    return {"brief": draft.model_dump(), "markdown": to_markdown(draft)}


def to_markdown(b: Brief) -> str:
    lines = ["# Talent Market Brief", "", "## Summary", b.summary, "", "## Insights"]
    lines += [f"- **[{i.confidence}]** {i.finding} _(based on {i.postings_behind} posting{'' if i.postings_behind == 1 else 's'})_"
              for i in b.insights] or ["- None"]
    r = b.recommendations
    lines += ["", "## Recommendations", f"- Suggested title: **{r.job_title}**",
              f"- Salary band: {r.salary_band}",
              f"- Lead the job description with: {', '.join(r.lead_skills) or 'n/a'}",
              "", f"## Hiring outlook: {b.hiring_outlook}", b.outlook_reason,
              "", "## Run notes"] + [f"- {n}" for n in b.run_notes]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 3. ROUTING: the two decisions live in the graph as conditional edges.
# --------------------------------------------------------------------------
def route_after_intake(state: ScoutState) -> str:
    return "plan_search" if state.get("clear") else "ask_user"   # decision 1


def route_after_fetch(state: ScoutState) -> str:                  # decision 2
    relevant = [p for p in state["postings"] if stats.is_relevant(p, state["role"])]
    if len(relevant) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    return "analyse"


# --------------------------------------------------------------------------
# 4. WIRING
# --------------------------------------------------------------------------
def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("ask_user", ask_user),
                     ("plan_search", plan_search), ("fetch", fetch),
                     ("broaden", broaden), ("analyse", analyse),
                     ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake,
                            {"plan_search": "plan_search", "ask_user": "ask_user"})
    g.add_edge("ask_user", "intake")          # re-read the request WITH the answers
    g.add_edge("plan_search", "fetch")
    g.add_conditional_edges("fetch", route_after_fetch,
                            {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "fetch")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)
    # The checkpointer is what lets a paused run resume on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())