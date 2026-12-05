"""Функція 5: executive summary з набору розрахованих метрик."""
from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from . import prompts
from .data import observation_end, to_jsonable
from .factcheck import FactCheckReport, check_text, flatten_numbers
from .llm import LLMClient
from .schemas import ExecutiveSummary


def compute_kpis(mart: pd.DataFrame, tables: dict, current, baseline) -> dict:
    """Набір KPI за два періоди (когорти за датою реєстрації + гроші за датою оплати)."""
    from .anomaly import parse_period

    cur, base = parse_period(current), parse_period(baseline)
    subs = tables["subscriptions"]
    paid = subs[subs["payment_status"] == "paid"]

    def block(a, b):
        u = mart[mart["registration_date"].between(a, b)]
        p = paid[paid["start_date"].between(a, b)]
        return {
            "period": [f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"],
            "new_users": len(u),
            "trial_rate_14d": u.loc[u["mature_14d"], "trial_14d"].mean(),
            "share_of_users_with_14d_observed": u["mature_14d"].mean(),
            "retention_d7": u.loc[u["mature_7d"], "retained_d7"].mean(),
            "paid_rate_of_new_users": u.loc[u["mature_30d"], "paid"].mean() if u["mature_30d"].any() else None,
            "share_of_users_with_30d_observed": u["mature_30d"].mean(),
            "new_paid_subscriptions": len(p),
            "revenue_usd": p["amount_usd"].sum(),
            "annual_plan_share": (p["plan_type"] == "annual").mean() if len(p) else None,
            "top_channels_by_new_users": u["marketing_channel"].value_counts().head(3).to_dict(),
        }

    k = {"baseline": block(*base), "current": block(*cur), "data_ends": f"{observation_end(tables):%Y-%m-%d}"}
    changes = {}
    for key in ["new_users", "trial_rate_14d", "retention_d7", "new_paid_subscriptions", "revenue_usd"]:
        a, b = k["baseline"][key], k["current"][key]
        if a and b is not None:
            changes[key] = {"abs_change": b - a, "rel_change_pct": (b - a) / a * 100}
    k["changes"] = changes
    return to_jsonable(k)


@dataclass
class SummaryResult:
    metrics: dict
    summary: ExecutiveSummary
    factcheck: FactCheckReport

    def to_markdown(self) -> str:
        s = self.summary
        md = [f"## 📝 Executive summary", f"### {s.headline}", "", "**Що сталося**"]
        md += [f"- {x}" for x in s.what_happened]
        md += ["", f"**Чому це важливо.** {s.why_it_matters}", "", "**Що робити далі**"]
        md += [f"- **{a.owner}:** {a.action} → _{a.expected_impact}_" for a in s.recommended_actions]
        md += ["", "**Ризики й обмеження даних**"] + [f"- {x}" for x in s.risks_and_caveats]
        md += ["", f"> 🔎 Fact-check: {self.factcheck.summary()}"]
        return "\n".join(md)


def executive_summary(metrics: dict, llm: LLMClient, audience: str = "the CEO and product leadership",
                      context: str = "", extra_findings: list[str] | None = None) -> SummaryResult:
    """`metrics`: будь-який JSON-сумісний словник уже порахованих метрик.
    `extra_findings`: короткі висновки інших функцій (наприклад, із декомпозиції аномалії)."""
    payload = dict(metrics)
    if extra_findings:
        payload["findings_from_other_analyses"] = extra_findings
    system = prompts.SUMMARY_SYSTEM.replace("{audience}", audience)
    user = prompts.SUMMARY_USER.format(context=context or "Subscription app.", metrics_json=json.dumps(payload, ensure_ascii=False))
    s = llm.structured(system=system, user=user, schema=ExecutiveSummary, task="executive_summary")
    nums = flatten_numbers(metrics)
    # для похідних беремо головні метрики (уникаємо комбінаторного вибуху і випадкових збігів)
    key = flatten_numbers({k: v for k, v in metrics.get("current", {}).items() if not isinstance(v, (dict, list))}) + \
        flatten_numbers({k: v for k, v in metrics.get("baseline", {}).items() if not isinstance(v, (dict, list))})
    # числа з extra_findings вважаються дозволеними: їх уже перевірили у функціях, що їх породили
    fc = check_text(s.model_dump_json(), nums + _nums_in(extra_findings), derive_from=key)
    return SummaryResult(metrics, s, fc)


def _nums_in(texts: list[str] | None) -> list[float]:
    from .factcheck import extract_numbers

    return [v for t in (texts or []) for _, v in extract_numbers(t)]
