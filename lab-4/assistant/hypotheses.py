"""Функція 2: генерація гіпотез, підкріплених цифрами.

Pipeline: Pandas будує «fact sheet» (сегментні метрики проти решти користувачів зі
статистичним тестом, тренди, продуктові факти) → LLM обирає і формулює гіпотези,
посилаючись на id фактів → код перевіряє, що id існують, а числа в тексті беруться
саме з процитованих фактів.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import pandas as pd

from . import prompts
from .data import to_jsonable
from .factcheck import FactCheckReport, check_text, flatten_numbers
from .llm import LLMClient
from .schemas import Hypothesis, HypothesisList

RATE_METRICS = {
    # metric: (column, maturity flag, людська назва)
    "trial_rate_14d": ("trial_14d", "mature_14d", "частка користувачів, що почали trial за 14 днів"),
    "paid_rate": ("paid", "mature_30d", "частка користувачів з оплаченою підпискою"),
    "retention_d7": ("retained_d7", "mature_7d", "частка, що повернулися в дні 1-7"),
}
DIMENSIONS = ["marketing_channel", "platform", "country", "registration_month"]


def _ztest_p(x1: int, n1: int, x2: int, n2: int) -> float:
    if min(n1, n2) == 0:
        return 1.0
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (x1 / n1 - x2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def segment_rate_facts(mart: pd.DataFrame, min_n: int = 50, top_countries: int = 10) -> list[dict]:
    facts = []
    top_c = set(mart["country"].value_counts().head(top_countries).index)
    for metric, (col, mature, label) in RATE_METRICS.items():
        base = mart[mart[mature]]
        overall = base[col].mean()
        for dim in DIMENSIONS:
            for seg, g in base.groupby(dim):
                if dim == "country" and seg not in top_c:
                    continue
                rest = base[base[dim] != seg]
                n, x = len(g), int(g[col].sum())
                if n < min_n or len(rest) == 0:
                    continue
                rv = rest[col].mean()
                facts.append({
                    "type": "segment_rate", "metric": metric, "metric_definition": label,
                    "dimension": dim, "segment": str(seg), "n_users": n,
                    "value": g[col].mean(), "rest_value": rv, "overall_value": overall,
                    "diff_pp": (g[col].mean() - rv) * 100,
                    "lift_vs_rest": g[col].mean() / rv if rv else None,
                    "p_value": _ztest_p(x, n, int(rest[col].sum()), len(rest)),
                })
    return facts


def trend_facts(mart: pd.DataFrame, tables: dict) -> list[dict]:
    out = []
    by_m = mart.groupby("registration_month")
    reg = by_m.size()
    out.append({"type": "trend", "metric": "registrations_per_month", "values": reg.to_dict(),
                "note": "останній місяць може бути неповним"})
    for metric, (col, mature, label) in RATE_METRICS.items():
        g = mart.groupby("registration_month").agg(rate=(col, "mean"), n=(col, "size"), mature_share=(mature, "mean"))
        out.append({
            "type": "trend", "metric": f"{metric}_by_registration_month", "metric_definition": label,
            "values": g["rate"].to_dict(),
            "immature_months": [m for m, v in g["mature_share"].items() if v < 1.0],
        })
    ev = tables["events"]
    dow = ev["event_timestamp"].dt.day_name().value_counts()
    out.append({"type": "activity_pattern", "metric": "events_by_weekday", "values": dow.to_dict(),
                "max_to_min_ratio": dow.max() / dow.min()})
    return out


def product_facts(mart: pd.DataFrame, tables: dict) -> list[dict]:
    out = []
    m14 = mart[mart["mature_14d"]]
    # активація: повернення в перший тиждень vs trial
    for flag, g in m14.groupby("retained_d7"):
        out.append({"type": "activation", "metric": "trial_rate_14d", "segment": f"retained_d7={flag}",
                    "n_users": len(g), "value": g["trial_14d"].mean()})
    # улюблений тип контенту і конверсія
    ev = tables["events"]
    views = ev[ev["event_name"] == "view_content"].dropna(subset=["content_type"])
    fav = views.groupby("user_id")["content_type"].agg(lambda s: s.value_counts().idxmax())
    mm = m14.assign(fav_content=m14["user_id"].map(fav)).dropna(subset=["fav_content"])
    for ct, g in mm.groupby("fav_content"):
        out.append({"type": "content", "metric": "trial_rate_14d", "segment": f"favourite_content={ct}",
                    "n_users": len(g), "value": g["trial_14d"].mean(), "avg_content_views": g["n_content_views"].mean()})
    # монетизація
    subs = tables["subscriptions"]
    payers = mart[mart["paid"]]
    out.append({"type": "monetization", "metric": "plan_mix_among_payers",
                "values": payers["plan_type"].value_counts(normalize=True).to_dict(), "n_payers": len(payers)})
    out.append({"type": "monetization", "metric": "trial_to_paid_rate",
                "value": mart.loc[mart["trial_14d"] & mart["mature_30d"], "paid"].mean(),
                "n_users": int((mart["trial_14d"] & mart["mature_30d"]).sum())})
    out.append({"type": "monetization", "metric": "cancel_rate_among_payers",
                "value": payers["cancelled"].mean(), "n_payers": len(payers)})
    out.append({"type": "data_quality", "metric": "payment_status_counts",
                "values": subs["payment_status"].value_counts().to_dict()})
    return out


def build_fact_sheet(mart: pd.DataFrame, tables: dict, max_segment_facts: int = 30, max_per_dimension: int = 8) -> list[dict]:
    seg = sorted(segment_rate_facts(mart), key=lambda f: (f["p_value"], -abs(f["diff_pp"])))
    # квота на розріз: інакше сильний часовий ефект (registration_month) витісняє канали/країни
    picked, per_dim = [], {}
    for f in seg:
        if per_dim.get(f["dimension"], 0) < max_per_dimension:
            picked.append(f)
            per_dim[f["dimension"]] = per_dim.get(f["dimension"], 0) + 1
    seg = picked[:max_segment_facts]
    facts = seg + trend_facts(mart, tables) + product_facts(mart, tables)
    facts = [to_jsonable(f) for f in facts]
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i:02d}"
    return [{"id": f.pop("id"), **f} for f in facts]


@dataclass
class CheckedHypothesis:
    h: Hypothesis
    missing_ids: list[str]
    factcheck: FactCheckReport
    uncited_numbers: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.missing_ids or not self.h.evidence_fact_ids:
            return "❌ немає валідних посилань на факти"
        if self.factcheck.unverified:
            return "⚠️ є числа, яких немає в даних: " + ", ".join(c.raw for c in self.factcheck.unverified)
        if self.uncited_numbers:
            return "🟡 числа з непроцитованих фактів: " + ", ".join(self.uncited_numbers)
        return "✅ числа підтверджені"


@dataclass
class HypothesesResult:
    facts: list[dict]
    items: list[CheckedHypothesis]

    def to_markdown(self) -> str:
        md = [f"## Гіпотези ({len(self.items)})", f"_Згенеровано з {len(self.facts)} фактів, порахованих у Pandas._", ""]
        for i, c in enumerate(self.items, 1):
            h = c.h
            md += [f"### {i}. {h.title}  `[{h.priority}]`", h.statement, "",
                   f"- **Чому важливо:** {h.why_it_matters}",
                   f"- **Як перевірити:** {h.how_to_test}",
                   f"- **Факти:** {', '.join(h.evidence_fact_ids)} · **Перевірка:** {c.status}", ""]
        return "\n".join(md)

    def facts_frame(self) -> pd.DataFrame:
        return facts_table(self.facts)


def facts_table(facts: list[dict]) -> pd.DataFrame:
    """Компактний вигляд fact sheet для людини: лише порівняння сегментів з рештою і тільки ті колонки,
    за якими перевіряють гіпотези. Моделі й далі передається повний fact sheet (усі типи фактів)."""
    seg = pd.DataFrame([f for f in facts if f["type"] == "segment_rate"])
    out = pd.DataFrame({
        "id": seg["id"],
        "метрика": seg["metric"],
        "розріз": seg["dimension"],
        "сегмент": seg["segment"],
        "користувачів": seg["n_users"].astype(int),
        "сегмент, %": (seg["value"] * 100).round(1),
        "решта, %": (seg["rest_value"] * 100).round(1),
        "різниця, п.п.": seg["diff_pp"].round(1),
        "p-value": seg["p_value"].map(lambda p: "< 0.0001" if p < 0.0001 else f"{p:.4f}"),
    })
    return out.set_index("id")


def suggest_hypotheses(mart: pd.DataFrame, tables: dict, llm: LLMClient, n: int = 7, context: str = "") -> HypothesesResult:
    facts = build_fact_sheet(mart, tables)
    by_id = {f["id"]: f for f in facts}
    system = prompts.HYP_SYSTEM.replace("{n}", str(n))
    user = prompts.HYP_USER.format(context=context or "Subscription app.", facts_json=json.dumps(facts, ensure_ascii=False),
                                   n=n)
    res = llm.structured(system=system, user=user, schema=HypothesisList, task="hypotheses")
    all_numbers = flatten_numbers(facts)
    items = []
    for h in res.hypotheses:
        ids = [i.strip() for i in h.evidence_fact_ids]
        missing = [i for i in ids if i not in by_id]
        cited = flatten_numbers([by_id[i] for i in ids if i in by_id])
        text = f"{h.title}. {h.statement}"
        fc = check_text(text, cited, derive_from=cited)
        # число не з процитованих фактів, але є деінде в fact sheet: м'якше попередження
        uncited = []
        if fc.unverified:
            fc_all = check_text(" ".join(c.raw for c in fc.unverified), all_numbers, derive_from=[])
            uncited = [c.raw for c in fc_all.checks if c.status == "direct"]
            for c in fc.checks:
                if c.raw in uncited:
                    c.status = "uncited"
        items.append(CheckedHypothesis(h, missing, fc, uncited))
    return HypothesesResult(facts, items)
