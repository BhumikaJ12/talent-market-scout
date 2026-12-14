# Talent Market Scout Agent: write-up

Repository: https://github.com/BhumikaJ12/talent-market-scout

## Architecture
The agent is an explicit LangGraph `StateGraph` with a typed state (`ScoutState`, a
`TypedDict`). The state is the shared notebook for a run: the parsed request, the search
plan, the postings, a retry counter, the computed facts and the final brief. Each node
returns only the fields it changes, and `run_notes` has a reducer so notes append.

Nodes: `intake` -> `plan_search` -> `fetch` -> `analyse` -> `write_brief`, plus `ask_user`
and `broaden`. There are two routing decisions, both conditional edges:
1. **Is the request clear?** If not, go to `ask_user`; otherwise plan the search.
2. **Are there enough relevant postings?** If fewer than 15, `broaden` (wider date range,
   plain role title) and fetch again, at most twice; then continue with what we have.

The jobs API is a LangChain `@tool` (`search_jobs`) bound to the model, which chooses the
calls. Structured output uses Pydantic models for the parsed request, the search plan,
skill extraction and the brief. I split the work deliberately: **every number is computed
in Python** (`stats.py`), and the model only extracts skills and writes sentences. That is
how each figure in a brief traces back to `facts.json` and `postings.json`. Confidence
tags are set in code (High: 30 or more postings, Medium: 10 to 29, Low: below 10). For an
insight that names skills or employers, the evidence is the weakest named item's own count.
For pay, only employer-stated salaries count, because Adzuna also supplies its own estimates.

## Human-in-the-loop
The pause is in `ask_user`, which calls `interrupt()` with the clarifying questions. The
graph is compiled with a `MemorySaver` checkpointer, so the state is saved under a
`thread_id` when it pauses. The caller shows the questions, collects answers, and calls
`graph.invoke(Command(resume=answers))` on the same thread. The graph continues from that
node, `interrupt()` returns the answers, and the flow goes back to `intake`, now with the
answers in the prompt. The agent pauses at most once: if the answers are still vague, it
continues with stated assumptions in the run notes, so it cannot loop forever. A clear
request such as "Data Analyst, Bangalore" skips the pause. I ran both: "Engineer, Texas"
paused, asked what kind of engineer and which part of Texas, and resumed correctly.

## Failure modes
- **Thin evidence.** Adzuna returns only a short snippet of each description, so skill
  counts are low (SQL appears in 4 of 49 Bangalore postings). I report them as skills seen
  in the available snippets and tag them Low rather than call them market requirements.
- **Estimated pay.** Many Adzuna salaries are estimates. In the Texas run, 40 of 48 pay
  figures were estimates. The brief separates them and the confidence counts only
  employer-stated pay, but the median is still calculated over both.
- **One employer can skew results.** In the Texas sample one employer had 15 of 48
  postings, which likely inflated some skill counts. The agent counts postings, not
  distinct hiring needs.
- **Crude relevance.** Relevance is a title-word match, so it can drop good postings or
  keep weak ones.
- **Model variation.** Skill extraction varies a little between runs and models. The
  hiring outlook uses demand-side data only; candidate supply is not measured.
- **What I could not test live.** My API budget limited live runs to about 50 postings and
  one result page per search. The broadening loop and the batching for more than 200
  postings are covered only by offline tests with a fake LLM and fake jobs API, not by
  live runs. The free-tier limits also forced a call budget and a response cache.
- **Persistence.** `MemorySaver` is in memory, so a restart loses paused runs.

## What's next
1. A second pause so the user approves or edits the search plan before fetching.
2. Parallel batch analysis with LangGraph's `Send`, and fetching full descriptions.
3. A small web UI that handles the pause, and a persistent checkpointer.
4. A `Store` that remembers preferences such as currency across runs.
5. A hand-labelled evaluation set to measure skill extraction, and a pay median
   calculated separately for employer-stated salaries.
6. Detecting near-duplicate postings from one employer.

## How I built it
The brief allows AI coding tools, and I used an AI assistant to help build and debug this
project. LangGraph was new to me. I set up the environment, ran the agent against the
real Adzuna API and a real model, and fixed problems the runs exposed: the retired model
name, overconfident pay and skill confidence tags, and a bug that matched short skill
names inside ordinary words. I am continuing to study the graph code so I can explain every
part.