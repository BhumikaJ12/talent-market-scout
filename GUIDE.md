# LangGraph in plain language (read this before the code)

You already know pipelines from your YouTube summarizer. LangGraph is the same idea,
with three upgrades: shared **state**, **decisions** between steps, and the ability
to **pause for a human**.

## The 6 ideas

| Idea | Plain meaning | Where in the code |
|---|---|---|
| **State** | A shared notebook all steps read and write | `ScoutState` in `scout/graph.py` |
| **Node** | One step. A function: state in, updates out | `intake`, `fetch`, `analyse`... |
| **Edge** | "After this step, go to that step" | `add_edge` |
| **Conditional edge** | A decision: the next step depends on the state | `route_after_intake`, `route_after_fetch` |
| **interrupt()** | Freeze the run and ask the human | `ask_user` |
| **Checkpointer** | Saves the state at each step so a paused run can continue | `MemorySaver` in `build_graph` |

## The flow

```
START -> intake -- clear? --yes--> plan_search -> fetch -- enough? --yes--> analyse -> write_brief -> END
                     |no                                     |too few (max 2x)
                     v                                       v
                  ask_user (PAUSE) -> back to intake       broaden -> fetch
```

## How the pause works (the part they will ask about)
1. `graph.invoke(...)` runs until a node calls `interrupt(...)`.
2. LangGraph saves the state with the checkpointer under a `thread_id` and returns
   control with `__interrupt__` holding the questions.
3. The app shows the questions and collects answers.
4. `graph.invoke(Command(resume=answers), same thread_id)` continues from that node;
   `interrupt()` now **returns** the answers.
5. Without a checkpointer there is nowhere to save the state, so resume is impossible.
   A different `thread_id` would start a brand-new run.
Note: on resume, the node that called `interrupt()` runs again from its start, so put
nothing before `interrupt()` that must not repeat.

## Design decisions worth saying out loud
- **Numbers come from code, not the LLM** (`scout/stats.py`). The LLM extracts skills
  and writes sentences. Medians, shares and counts are computed in Python, so every
  figure traces back to real postings.
- **Confidence is set by code thresholds** (High >= 30, Medium 10-29, Low < 10 postings).
  Reason: with ~30+ postings a median is stable; with under 10, one odd posting moves it.
- **Skills counted once per posting**, with spelling variants merged (Postgres = PostgreSQL).
- **The pause happens once.** If answers are still vague, we continue with stated
  assumptions and record them in the run notes, so the loop can never be endless.
- **Retry cap is a counter in state** (`retries`), checked by the routing function.
- **Broadening is deterministic code** (double the date range, add the plain role title).
- **Failures degrade gracefully.** API errors are retried with backoff, then recorded in
  run notes. If nothing is found, the brief says so instead of inventing numbers.

## What it gets wrong (be honest in the write-up)
- Relevance filter is a crude title-word match: it can drop good postings or keep poor ones.
- Salary: hourly detection is a guess (midpoint under 1000). Adzuna salaries are often
  *predicted*, not employer-stated, and Adzuna data coverage is uneven across countries.
- Skills rely on the first 800 characters of each description and one LLM pass.
- The outlook (Favourable / Competitive / Hard to fill) is the model's judgement from
  demand and pay facts. There is no supply-side data (number of candidates).
- Batches run one after another, not in parallel.
- `MemorySaver` is in-memory only: a server restart loses paused runs.

## Next steps once this runs
1. Get keys: Adzuna (free) and one LLM provider; copy `.env.example` to `.env`.
2. `python main.py "Data Analyst, Bangalore"` then `python main.py "Engineer, Texas"`.
   These create the two required sample folders in `samples/`.
3. Read `graph.py` once, then change something small yourself (a threshold, a
   prompt, a new note) and re-run the tests. That is how you will learn it.
4. Extras, in value order: a second pause to approve the search plan; parallel
   batches with `Send`; a small Streamlit page that handles the pause; a `Store` for
   remembering currency.

## Likely questions in the walkthrough, with short answers
- **Why a graph and not one prompt?** Different steps need different behaviour and
  decisions (ask, retry, continue); a graph makes those explicit, testable and resumable.
- **What is in your state and why?** See the table above: each field is written by one
  node and read by later ones; `run_notes` has a reducer so notes append.
- **What does interrupt() do and why a checkpointer?** See "How the pause works".
- **How do you stop the retry loop?** A `retries` counter; routing returns "analyse" once it hits 2.
- **How do you handle 250 postings?** `stats.batches` splits skill extraction into
  groups of 40, then results are merged and counted in code.
- **How do you trust a number?** It was computed in `stats.py` from the posting data.
- **What if the LLM returns bad output?** `structured()` retries up to 3 times; a failed
  skill batch is skipped and noted, not fatal.
