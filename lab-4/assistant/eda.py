"""Функція 1: автоматичний EDA. Числа рахує Pandas, LLM дає інтерпретацію."""
from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from . import prompts
from .factcheck import FactCheckReport, check_text, extract_numbers, flatten_numbers
from .llm import LLMClient
from .profiling import profile_dataframe
from .schemas import EDAInterpretation

SEV_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}


@dataclass
class EDAResult:
    name: str
    profile: dict
    interpretation: EDAInterpretation | None
    factcheck: FactCheckReport | None

    def columns_table(self) -> pd.DataFrame:
        rows = []
        for c in self.profile["columns"]:
            st = c.get("stats", {})
            if c["kind"] == "numeric":
                summary = f"median={st.get('median')}, mean={st.get('mean')}, min={st.get('min')}, max={st.get('max')}"
            elif c["kind"] in ("categorical", "boolean"):
                summary = ", ".join(f"{t['value']} ({t['share_pct']:.1f}%)" for t in st.get("top_values", [])[:4])
            elif c["kind"].startswith("datetime"):
                summary = f"{st.get('min')} … {st.get('max')} ({st.get('span_days')} дн.)"
            else:
                summary = ""
            rows.append({"колонка": c["column"], "тип": c["kind"], "пропуски, %": round(c["missing_pct"], 2),
                         "унікальних": c["n_unique"], "коротко": summary})
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        p, it = self.profile, self.interpretation
        md = [f"## Auto-EDA: `{self.name}`",
              f"**{p['n_rows']:,} рядків × {p['n_cols']} колонок**".replace(",", " ")
              + f", дублікатів рядків: {p.get('duplicate_rows', 0)}",
              "", "### Профіль колонок (Pandas)", self.columns_table().to_markdown(index=False), "",
              "### Правила якості (детерміновано)"]
        md += [f"- {SEV_ICON[f['severity']]} `{f['column'] or 'dataset'}`: {f['detail']}" for f in p["quality_flags"]] or ["- немає"]
        if it is None:
            return "\n".join(md)
        md += ["", "### Інтерпретація (LLM)", it.overview, "", "**Колонки:**"]
        md += [f"- `{c.column}`: {c.insight}" for c in it.column_insights]
        md += ["", "**Проблеми якості (за пріоритетом):**"]
        md += [f"- {SEV_ICON[q.severity]} `{q.column}`: {q.issue} → *{q.recommendation}*" for q in it.quality_issues]
        md += ["", "**Що врахувати в аналізі:**"] + [f"- {x}" for x in it.analysis_caveats]
        md += ["", "**Наступні кроки:**"] + [f"- {x}" for x in it.next_steps]
        if self.factcheck:
            md += ["", f"> 🔎 Fact-check: {self.factcheck.summary()}"]
        return "\n".join(md)


def auto_eda(df: pd.DataFrame, name: str, llm: LLMClient | None, context: str = "", reference_date=None) -> EDAResult:
    """Профіль таблиці + текстова інтерпретація від LLM (якщо llm=None, лише профіль)."""
    profile = profile_dataframe(df, name, reference_date=reference_date)
    if llm is None or profile["n_rows"] == 0:
        return EDAResult(name, profile, None, None)
    user = prompts.EDA_USER.format(
        context=context or "Product analytics dataset.",
        name=name,
        profile_json=json.dumps(profile, ensure_ascii=False, default=str),
    )
    interp = llm.structured(system=prompts.EDA_SYSTEM, user=user, schema=EDAInterpretation, task=f"eda:{name}")
    # числа з текстів правил якості (">1.5× середнього", "2.4%") теж є даними, які бачила модель
    flag_nums = [v for f in profile.get("quality_flags", []) for _, v in extract_numbers(str(f.get("detail", "")))]
    fc = check_text(interp.model_dump_json(), flatten_numbers(profile) + flag_nums, derive_from=[])
    return EDAResult(name, profile, interp, fc)


def plot_profile(df: pd.DataFrame, profile: dict, max_plots: int = 6):
    """Розподіли ключових колонок: гістограми числових, топ-значення категоріальних, динаміка дат."""
    cols = [c for c in profile["columns"] if c["kind"] in ("numeric", "categorical", "datetime")][:max_plots]
    if not cols:
        return None
    n = len(cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.4 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        s = df[c["column"]]
        if c["kind"] == "numeric":
            s.dropna().plot.hist(ax=ax, bins=30, color="#4C72B0")
        elif c["kind"] == "categorical":
            s.astype("string").fillna("<NA>").value_counts().head(8).sort_values().plot.barh(ax=ax, color="#55A868")
        else:
            pd.to_datetime(s).dt.to_period("W").value_counts().sort_index().plot(ax=ax, color="#C44E52")
        ax.set_title(f"{c['column']} ({c['kind']})", fontsize=10)
        ax.set_ylabel("")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Розподіли: {profile['name']}", fontsize=12)
    fig.tight_layout()
    return fig
