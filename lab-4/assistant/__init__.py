"""AI-асистент продуктового аналітика (ЛР4).

Швидкий старт:
    from assistant import Assistant
    a = Assistant.from_dir("data")
    a.eda("users"); a.ask("Топ-5 країн за виручкою"); a.hypotheses()
    a.explain("trial_rate", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31")
"""
from __future__ import annotations

from pathlib import Path

from .anomaly import METRICS, detect_anomalies, explain_metric_change, metric_by_week
from .config import get_settings
from .data import build_user_mart, daily_metrics, load_tables, observation_end
from .eda import auto_eda, plot_profile
from .factcheck import check_text
from .hypotheses import suggest_hypotheses
from .llm import LLMClient, LLMError
from .nl2pandas import ask
from .summary import compute_kpis, executive_summary

DATASET_CONTEXT = (
    "Subscription mobile app with educational content (articles, videos, podcasts, courses, quizzes). "
    "Funnel: registration -> open_app / view_content -> start_trial -> purchase (monthly 8.99 USD or annual 79.99 USD) "
    "-> optional cancel_subscription. Tables were cleaned in a previous lab (labels normalised, 'Unknown' = missing). "
    "Data covers 2026-01-01 .. 2026-08-06."
)


class Assistant:
    """Фасад: тримає дані, вітрину і LLM-клієнт; кожен метод = одна функція асистента."""

    def __init__(self, tables: dict, llm: LLMClient | None = None, context: str = DATASET_CONTEXT):
        self.tables = tables
        self.mart = build_user_mart(tables)
        self.llm = llm or LLMClient()
        self.context = context

    @classmethod
    def from_dir(cls, data_dir: str | Path | None = None, **kw) -> "Assistant":
        return cls(load_tables(data_dir or get_settings().data_dir), **kw)

    @property
    def all_tables(self) -> dict:
        return {**self.tables, "user_mart": self.mart}

    def eda(self, table: str, use_llm: bool = True):
        df = self.all_tables[table]
        return auto_eda(df, table, self.llm if use_llm else None, self.context, reference_date=observation_end(self.tables))

    def hypotheses(self, n: int = 7):
        return suggest_hypotheses(self.mart, self.tables, self.llm, n=n, context=self.context)

    def ask(self, question: str):
        return ask(question, self.all_tables, self.llm)

    def explain(self, metric: str, current, baseline=None, dims=None, use_llm: bool = True):
        kw = {"dims": dims} if dims else {}
        return explain_metric_change(metric, current, baseline, mart=self.mart, tables=self.tables,
                                     llm=self.llm if use_llm else None, context=self.context, **kw)

    def summary(self, current, baseline, audience: str = "the CEO and product leadership", extra_findings=None):
        k = compute_kpis(self.mart, self.tables, current, baseline)
        return executive_summary(k, self.llm, audience=audience, context=self.context, extra_findings=extra_findings)


__all__ = [
    "Assistant", "LLMClient", "LLMError", "METRICS", "ask", "auto_eda", "build_user_mart", "check_text",
    "compute_kpis", "daily_metrics", "detect_anomalies", "executive_summary", "explain_metric_change",
    "load_tables", "metric_by_week", "plot_profile", "suggest_hypotheses",
]
