"""Command-line runner. Usage:  python main.py "Engineer, Texas"

Shows how the pause works from the OUTSIDE:
  1. graph.invoke(...) runs until interrupt() and returns "__interrupt__"
  2. we ask the user the questions
  3. graph.invoke(Command(resume=answers), same config) continues the SAME run
"""
import json
import re
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph


def run(request: str, outdir: str = "samples") -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # identifies this run
    result = graph.invoke({"request": request, "run_notes": []}, config)
    asked = []
    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        asked += questions
        print("\nI need a bit more detail:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)  # resume same thread
    slug = re.sub(r"[^a-z0-9]+", "_", request.lower()).strip("_")[:40]
    folder = Path(outdir) / slug
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(result["brief"], indent=2))
    (folder / "brief.md").write_text(result["markdown"])
    (folder / "questions_asked.json").write_text(json.dumps(asked, indent=2))
    # Evidence trail: every number in the brief is computed from these postings.
    (folder / "facts.json").write_text(json.dumps(result["facts"], indent=2, default=str))
    (folder / "postings.json").write_text(json.dumps(result["postings"], indent=2))
    print("\n" + result["markdown"] + f"\n\nSaved to {folder}/")
    return result


if __name__ == "__main__":
    run(" ".join(sys.argv[1:]) or input("Hiring request: "))