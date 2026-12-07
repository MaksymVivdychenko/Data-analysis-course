"""Схеми структурованих відповідей LLM (Pydantic → JSON Schema).

Схеми навмисно пласкі (рядки, числа, списки об'єктів, enum через Literal): такі
схеми надійно підтримує response_schema у Gemini API.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["low", "medium", "high"]
Priority = Literal["high", "medium", "low"]


# ---------------------------------------------------------------- 1. Auto-EDA
class ColumnInsight(BaseModel):
    column: str
    insight: str = Field(description="1-2 sentences on what the distribution means for the business")


class QualityIssue(BaseModel):
    column: str = Field(description="column name or 'dataset'")
    issue: str
    severity: Severity
    recommendation: str


class EDAInterpretation(BaseModel):
    overview: str = Field(description="2-4 sentences: what this table is and what it can be used for")
    column_insights: list[ColumnInsight]
    quality_issues: list[QualityIssue]
    analysis_caveats: list[str] = Field(description="things an analyst must keep in mind before using the data")
    next_steps: list[str]


# ------------------------------------------------------------- 2. Hypotheses
class Hypothesis(BaseModel):
    title: str = Field(description="short, max ~10 words")
    statement: str = Field(description="the observation + suspected cause, with concrete numbers from the cited facts")
    evidence_fact_ids: list[str] = Field(description="ids of facts (e.g. F07) that support this hypothesis")
    why_it_matters: str
    how_to_test: str = Field(description="concrete check: data slice, test, or experiment")
    priority: Priority


class HypothesisList(BaseModel):
    hypotheses: list[Hypothesis]


# ------------------------------------------------------------ 3. NL → Pandas
class CodeAnswer(BaseModel):
    feasible: bool = Field(description="false if the question cannot be answered with the available tables")
    reason_if_not_feasible: str = Field(description="empty string if feasible")
    interpretation: str = Field(description="how you understood the question (metric definitions, filters, period)")
    assumptions: list[str]
    code: str = Field(description="pandas code that assigns the final answer to a variable named `result`")
    result_description: str = Field(description="what `result` contains (columns/meaning), WITHOUT guessing any values")


# --------------------------------------------------------- 4. Anomalies
class Driver(BaseModel):
    dimension: str
    segment: str
    explanation: str


class CauseHypothesis(BaseModel):
    hypothesis: str
    supporting_evidence: str
    how_to_verify: str
    confidence: Severity


class AnomalyExplanation(BaseModel):
    headline: str = Field(description="one sentence: what changed and by how much")
    is_localized: bool = Field(description="true if the change is concentrated in few segments, false if it is broad-based")
    localization_reasoning: str
    top_drivers: list[Driver]
    cause_hypotheses: list[CauseHypothesis]
    data_caveats: list[str]


# ------------------------------------------------------ 5. Executive summary
class Action(BaseModel):
    action: str
    owner: str = Field(description="team/role, e.g. Product, Marketing, Data")
    expected_impact: str


class ExecutiveSummary(BaseModel):
    headline: str = Field(description="the single most important takeaway, max ~20 words")
    what_happened: list[str] = Field(description="3-5 bullet points with key numbers")
    why_it_matters: str
    recommended_actions: list[Action]
    risks_and_caveats: list[str]
