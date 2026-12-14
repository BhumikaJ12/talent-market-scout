# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst,
Bangalore") into an evidence-backed market brief: demand, pay, skills and hiring outlook.

## What it does
1. Parses the request; if the role or location is ambiguous it **pauses** (`interrupt()`),
   asks 1-3 questions, and **resumes on the same thread** with the answers.
2. Plans a search, then lets the LLM call an Adzuna jobs **tool** (`@tool`); dedupes results.
3. If too few relevant postings, **broadens** the search (at most 2 times), then continues
   with what it has and says so in the brief.
4. Computes salary, demand and skill statistics **in code**; the LLM only extracts skills
   (in batches when there are more than 200 postings) and writes the sentences.
5. Writes a structured brief (Pydantic) as JSON and Markdown with confidence tags.

## Setup
Requires Python 3.10 or newer (tested on 3.12).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your Adzuna and LLM keys
python main.py "Data Analyst, Bangalore"
python main.py "Engineer, Texas"      # triggers the clarifying pause
python -m pytest                      # offline tests, no keys needed
```

## Configuration (`.env`)
| Variable | Meaning |
|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free Adzuna API credentials |
| `LLM_PROVIDER` | `openai` (default), `google` or `anthropic` |
| `LLM_MODEL` | Model name for the chosen provider |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Key for the chosen provider |
| `ADZUNA_MAX_CALLS` | Max real Adzuna calls per run (default 6) |
| `LLM_TIMEOUT_S` | Seconds before a stuck model request is cancelled (default 90) |

For Google or Anthropic also install `langchain-google-genai` or `langchain-anthropic`.

**Tested with:** Google Gemini 3.5 Flash Lite (`LLM_PROVIDER=google`,
`LLM_MODEL=gemini-3.5-flash-lite`), real Adzuna data, and 18 offline tests with a fake LLM
and a fake jobs API. Model names change often, so adjust `LLM_MODEL` if yours is retired.

## Outputs
Each run writes to `samples/<request>/`:
- `brief.json`, `brief.md`: the final brief
- `questions_asked.json`: clarifying questions the agent asked, if any
- `facts.json`: every number the brief uses, computed in code
- `postings.json`: the deduplicated postings those numbers come from

## Layout
- `scout/graph.py` state, nodes, routing, interrupt, wiring
- `scout/tools.py` Adzuna `@tool` with disk cache, call budget and retry/backoff
- `scout/stats.py` all numbers (salary, skills, dedupe, confidence thresholds)
- `scout/models.py` Pydantic schemas for structured output
- `scout/llm.py` provider setup, structured output with retries, quota fail-fast
- `tests/` offline tests
- `GUIDE.md` design notes

## Design decisions
- **Numbers come from code, not the LLM.** The model never does arithmetic.
- **Confidence tags** are set by code: High at 30 or more postings, Medium at 10-29,
  Low below 10. For an insight naming specific skills or employers, the evidence count is
  the weakest named item's own count. For pay insights it counts **employer-stated pay
  only**, because Adzuna also supplies its own estimates.
- **The pause happens once.** If the answers are still vague, the agent continues with
  stated assumptions in the run notes, so it cannot loop forever.
- **Failures degrade gracefully:** API errors are retried with backoff and recorded in the
  run notes; with no postings at all the brief says so instead of inventing figures.

## Known limitations
- Adzuna returns only a short snippet of each description, so skill counts are low and
  skills are only "seen in the available snippets", not market-wide requirements.
- Many Adzuna salaries are estimates. The brief separates employer-stated pay from
  estimates, but the median is calculated over both.
- One employer posting many near-identical jobs can skew demand and skills (in the
  Texas sample, one employer accounts for about a third of postings).
- Relevance is a simple title-word match, so it can drop good postings or keep poor ones.
- Skill extraction depends on the model and varies slightly between runs.
- Hourly pay is detected by a rule of thumb (midpoint under 1000).
- The hiring outlook uses demand-side data only; candidate supply is not measured.
- `MemorySaver` is in memory only, so a restart loses paused runs.
- Live Adzuna and LLM calls need your own keys; the offline tests cover graph logic only.
