# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst,
Bangalore") into an evidence-backed market brief: demand, pay, skills and hiring outlook.

## What it does
1. Parses the request; if role/location is ambiguous it **pauses** and asks 1-3 questions.
2. Plans a search, then lets the LLM call an Adzuna jobs **tool**; dedupes results.
3. If too few relevant postings, **broadens** the search (max 2 times).
4. Computes salary, demand and skill stats **in code**; the LLM extracts skills in batches.
5. Writes a structured brief (Pydantic) as JSON and Markdown with confidence tags.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add Adzuna + LLM keys
python main.py "Data Analyst, Bangalore"
python main.py "Engineer, Texas"      # triggers the clarifying pause
python -m pytest                      # offline tests, no keys needed
```
Outputs go to `samples/<request>/` (brief.json, brief.md, questions_asked.json).

## Layout
- `scout/graph.py` state, nodes, routing, interrupt, wiring
- `scout/tools.py` Adzuna `@tool` with retry/backoff
- `scout/stats.py` all numbers (salary, skills, dedupe, confidence)
- `scout/models.py` Pydantic schemas for structured output
- `tests/` offline tests with a fake LLM and fake jobs API
- `GUIDE.md` concepts and design notes

## Known limitations
See the "What it gets wrong" section in `GUIDE.md`. The live Adzuna and LLM calls
need your own keys; the offline tests cover the graph logic only.
