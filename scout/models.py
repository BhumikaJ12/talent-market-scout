"""Pydantic models = the "shapes" the LLM must answer in (structured output).

Why Pydantic instead of parsing free text? The model is forced to return
exactly these fields, so the rest of the code never has to guess.
"""
from typing import Literal

from pydantic import BaseModel, Field


class ParsedRequest(BaseModel):
    """What the LLM understood from the user's hiring request."""

    role: str = Field(description="Job role, e.g. 'Data Analyst'. Empty if unknown.")
    location: str = Field(description="City/state/country. Empty if unknown.")
    country: str = Field(
        description="Adzuna country code in lowercase: in, us, gb, au, ca, de, fr, sg ... "
        "Best guess from the location."
    )
    seniority: str = Field(default="", description="junior / mid / senior, or empty")
    remote: str = Field(default="", description="remote / on-site / hybrid, or empty")
    currency: str = Field(default="", description="Currency the user wants, or empty")
    is_clear: bool = Field(
        description="True only if role AND location are specific enough to search."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short clarifying questions. Empty if is_clear is true.",
    )


class SearchPlan(BaseModel):
    """The search plan the agent follows before fetching."""

    title_variants: list[str] = Field(description="2-4 job-title variants to search")
    location: str
    country: str
    max_days_old: int = Field(description="Only postings newer than this many days")
    target_postings: int = Field(description="How many postings we would like")


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Canonical skill names, e.g. 'PostgreSQL'")


class SkillBatch(BaseModel):
    items: list[PostingSkills]


class Insight(BaseModel):
    finding: str
    postings_behind: int = Field(description="How many postings support this finding")
    confidence: Literal["High", "Medium", "Low"] = "Low"  # overwritten in code


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    lead_skills: list[str]


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: list[str] = Field(default_factory=list)
