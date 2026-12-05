"""Функція 4: пояснення зміни метрики (декомпозиція по розрізах + гіпотези від LLM).

Для count/sum метрик внесок сегмента = його Δ / загальна Δ.
Для ratio-метрик (конверсії) Δ розкладається симетрично на:
  rate effect = w̄·(r₁−r₀): сегмент сам став кращим/гіршим;
  mix effect  = r̄·(w₁−w₀): змінилася частка сегмента в базі.
Сума ефектів по сегментах дорівнює загальній Δ.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import prompts
from .data import observation_end, to_jsonable
from .factcheck import FactCheckReport, check_text, flatten_numbers
from .llm import LLMClient
from .schemas import AnomalyExplanation

DEFAULT_DIMS = ["marketing_channel", "platform", "country"]

METRICS = {
    "registrations": {"kind": "count", "desc": "кількість нових реєстрацій"},
    "trial_rate": {"kind": "ratio", "desc": "частка нових користувачів, що почали trial за 14 днів", "col": "trial_14d", "mature": "mature_14d"},
    "paid_rate": {"kind": "ratio", "desc": "частка нових користувачів з оплаченою підпискою", "col": "paid", "mature": "mature_30d"},
    "retention_d7": {"kind": "ratio", "desc": "частка нових користувачів, що повернулися в дні 1-7", "col": "retained_d7", "mature": "mature_7d"},
    "revenue": {"kind": "sum", "desc": "виручка (USD) від оплачених підписок за датою старту"},
    "active_users": {"kind": "count", "desc": "унікальні користувачі з хоча б однією подією"},
}


def parse_period(p) -> tuple[pd.Timestamp, pd.Timestamp]:
    if isinstance(p, str):
        a, b = p.split(":")
        p = (a, b)
    a, b = pd.Timestamp(p[0]), pd.Timestamp(p[1])
    if b < a:
        raise ValueError(f"Кінець періоду {b.date()} раніше за початок {a.date()}")
    return a, b


def previous_period(cur: tuple[pd.Timestamp, pd.Timestamp]):
    length = cur[1] - cur[0]
    end = cur[0] - pd.Timedelta(days=1)
    return end - length, end


def metric_frame(metric: str, mart: pd.DataFrame, tables: dict, start, end, dims) -> pd.DataFrame:
    """Одиниці спостереження за період з колонками num/den і розрізами."""
    if metric not in METRICS:
        raise ValueError(f"Невідома метрика '{metric}'. Доступні: {', '.join(METRICS)}")
    spec = METRICS[metric]
    dims = list(dims)
    if metric in ("registrations", "trial_rate", "paid_rate", "retention_d7"):
        f = mart[mart["registration_date"].between(start, end)]
        num = f[spec["col"]].astype(float) if spec["kind"] == "ratio" else pd.Series(1.0, index=f.index)
        out = f[dims].assign(num=num, den=1.0)
        if spec["kind"] == "ratio":
            out["mature"] = f[spec["mature"]].values
        return out
    if metric == "revenue":
        s = tables["subscriptions"]
        s = s[(s["payment_status"] == "paid") & s["start_date"].between(start, end)]
        f = s.merge(mart[["user_id", *dims]], on="user_id", how="left")
        return f[dims].fillna("Unknown").assign(num=f["amount_usd"].values, den=1.0)
    if metric == "active_users":
        ev = tables["events"]
        uids = ev.loc[ev["event_timestamp"].between(start, end + pd.Timedelta(days=1), inclusive="left"), "user_id"].unique()
        f = mart[mart["user_id"].isin(uids)]
        return f[dims].assign(num=1.0, den=1.0)
    raise AssertionError


def _total(f: pd.DataFrame, kind: str) -> float:
    if kind == "ratio":
        return f["num"].sum() / f["den"].sum() if len(f) else np.nan
    return f["num"].sum()


def decompose(f0: pd.DataFrame, f1: pd.DataFrame, dim: str, kind: str) -> pd.DataFrame:
    a = f0.groupby(dim)[["num", "den"]].sum().add_suffix("_0")
    b = f1.groupby(dim)[["num", "den"]].sum().add_suffix("_1")
    t = a.join(b, how="outer").fillna(0.0)
    T0, T1 = _total(f0, kind), _total(f1, kind)
    delta = T1 - T0
    if kind == "ratio":
        t["value_0"] = t["num_0"] / t["den_0"].replace(0, np.nan)
        t["value_1"] = t["num_1"] / t["den_1"].replace(0, np.nan)
        r0 = t["value_0"].fillna(t["value_1"])
        r1 = t["value_1"].fillna(t["value_0"])
        w0 = t["den_0"] / t["den_0"].sum()
        w1 = t["den_1"] / t["den_1"].sum()
        t["share_0"], t["share_1"] = w0, w1
        t["rate_effect_pp"] = (w0 + w1) / 2 * (r1 - r0) * 100
        t["mix_effect_pp"] = (r0 + r1) / 2 * (w1 - w0) * 100
        t["effect"] = t["rate_effect_pp"] + t["mix_effect_pp"]
        t["contribution_share"] = t["effect"] / (delta * 100) if delta else np.nan
        t["n_0"], t["n_1"] = t["den_0"], t["den_1"]
    else:
        t["value_0"], t["value_1"] = t["num_0"], t["num_1"]
        t["share_0"] = t["num_0"] / t["num_0"].sum() if t["num_0"].sum() else np.nan
        t["share_1"] = t["num_1"] / t["num_1"].sum() if t["num_1"].sum() else np.nan
        t["effect"] = t["num_1"] - t["num_0"]
        t["contribution_share"] = t["effect"] / delta if delta else np.nan
        t["rel_change"] = t["effect"] / t["num_0"].replace(0, np.nan)
    # внесок відносно ваги сегмента: ~1 = сегмент рухався як усі, >>1 = непропорційно великий внесок
    t["contribution_vs_weight"] = t["contribution_share"] / t["share_0"].replace(0, np.nan)
    t["abs_effect"] = t["effect"].abs()
    return t.sort_values("abs_effect", ascending=False)


def _round(obj):
    """Округлює числа в payload: модель не переписує в текст «-6.8127 п.п.», а fact-check звіряє ті самі значення."""
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    if isinstance(obj, float) and not isinstance(obj, bool):
        return round(obj, 4 if abs(obj) < 1 else 2)
    return obj


def concentration(t: pd.DataFrame, total_delta: float, kind: str) -> dict:
    eff = t["effect"]
    absum = eff.abs().sum()
    same = np.sign(eff) == np.sign(total_delta)
    out = {
        "n_segments": int(len(t)),
        "top1_share_of_abs_effect": float(eff.abs().max() / absum) if absum else None,
        "top3_share_of_abs_effect": float(eff.abs().nlargest(3).sum() / absum) if absum else None,
        "segments_moving_with_total_pct": float(same.mean() * 100),
    }
    # Детермінована підказка: зміна локалізована, якщо є сегмент, що дає ≥50% зміни і робить це
    # непропорційно своїй вазі (≥1.8×), або якщо проти загального тренду рухається багато сегментів.
    sized = t[t["share_0"].fillna(0) >= 0.03]
    hot = sized[(sized["contribution_share"] >= 0.5) & (sized["contribution_vs_weight"] >= 1.8)]
    out["max_contribution_vs_weight"] = float(sized["contribution_vs_weight"].max()) if len(sized) else None
    out["disproportionate_segments"] = [str(i) for i in hot.index]
    out["breadth_hint"] = "localized" if len(hot) or out["segments_moving_with_total_pct"] < 60 else "broad"

    if kind == "ratio":
        big = t[(t["n_0"] >= 30) & (t["n_1"] >= 30)]
        rel = (big["value_1"] - big["value_0"]) / big["value_0"].replace(0, np.nan)
        out["rate_change_pp_by_segment_min_median_max"] = [float(x) for x in ((big["value_1"] - big["value_0"]) * 100).agg(["min", "median", "max"])] if len(big) else None
        out["relative_rate_change_min_median_max"] = [float(x) for x in rel.agg(["min", "median", "max"])] if len(big) else None
        out["total_rate_effect_pp"] = float(t["rate_effect_pp"].sum())
        out["total_mix_effect_pp"] = float(t["mix_effect_pp"].sum())
    return out


@dataclass
class AnomalyResult:
    metric: str
    baseline: tuple
    current: tuple
    totals: dict
    tables_by_dim: dict[str, pd.DataFrame]
    payload: dict
    explanation: AnomalyExplanation | None
    factcheck: FactCheckReport | None

    def to_markdown(self, top: int = 5) -> str:
        t = self.totals
        k = METRICS[self.metric]["kind"]
        fmt = (lambda v: f"{v * 100:.1f}%") if k == "ratio" else (lambda v: f"{v:,.0f}".replace(",", " "))
        ch = f"{t['delta'] * 100:+.1f} п.п." if k == "ratio" else f"{t['delta']:+,.0f}".replace(",", " ")
        md = [f"## 📉 Пояснення зміни: `{self.metric}`",
              f"*{METRICS[self.metric]['desc']}*", "",
              f"| | {self.baseline[0]:%Y-%m-%d} … {self.baseline[1]:%Y-%m-%d} | {self.current[0]:%Y-%m-%d} … {self.current[1]:%Y-%m-%d} | Δ |",
              "|---|---|---|---|",
              f"| значення | {fmt(t['baseline'])} | {fmt(t['current'])} | {ch} ({t['relative_change'] * 100:+.1f}%) |", ""]
        for w in self.payload.get("warnings", []):
            md.append(f"> ⚠️ {w}")
        for dim, tab in self.tables_by_dim.items():
            cols = ["value_0", "value_1", "rate_effect_pp", "mix_effect_pp", "effect", "contribution_share"] if k == "ratio" \
                else ["value_0", "value_1", "effect", "contribution_share"]
            md += ["", f"**Розріз `{dim}`** (топ-{top} за внеском)", tab[cols].head(top).to_markdown(floatfmt=".3f")]
        e = self.explanation
        if e:
            md += ["", "### Висновок (LLM)", f"**{e.headline}**", "",
                   f"**Характер зміни:** {'локалізована' if e.is_localized else 'широка, по всіх сегментах'}. {e.localization_reasoning}", "",
                   "**Основні драйвери:**"] + [f"- `{d.dimension}={d.segment}`: {d.explanation}" for d in e.top_drivers]
            md += ["", "**Гіпотези причин:**"] + [
                f"{i}. **{c.hypothesis}** _(впевненість: {c.confidence})_  \n   Докази: {c.supporting_evidence}  \n   Перевірка: {c.how_to_verify}"
                for i, c in enumerate(e.cause_hypotheses, 1)]
            md += ["", "**Застереження:**"] + [f"- {x}" for x in e.data_caveats]
        if self.factcheck:
            md += ["", f"> 🔎 Fact-check: {self.factcheck.summary()}"]
        return "\n".join(md)

    def plot(self, top: int = 6):
        dims = list(self.tables_by_dim)
        fig, axes = plt.subplots(1, len(dims), figsize=(5.2 * len(dims), 3.6), squeeze=False)
        for ax, dim in zip(axes[0], dims):
            t = self.tables_by_dim[dim].head(top).iloc[::-1]
            if "rate_effect_pp" in t:
                t[["rate_effect_pp", "mix_effect_pp"]].plot.barh(stacked=True, ax=ax, color=["#C44E52", "#8172B2"])
                ax.set_xlabel("внесок у Δ, п.п.")
            else:
                t["effect"].plot.barh(ax=ax, color="#4C72B0")
                ax.set_xlabel("внесок у Δ")
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title(dim)
            ax.set_ylabel("")
        fig.suptitle(f"Декомпозиція зміни {self.metric}")
        fig.tight_layout()
        return fig


def explain_metric_change(metric: str, current, baseline=None, *, mart: pd.DataFrame, tables: dict,
                          llm: LLMClient | None, dims=DEFAULT_DIMS, context: str = "", min_segment: int = 20) -> AnomalyResult:
    cur = parse_period(current)
    base = parse_period(baseline) if baseline is not None else previous_period(cur)
    if metric not in METRICS:
        raise ValueError(f"Невідома метрика '{metric}'. Доступні: {', '.join(METRICS)}")
    spec = METRICS[metric]
    kind = spec["kind"]
    f0 = metric_frame(metric, mart, tables, *base, dims)
    f1 = metric_frame(metric, mart, tables, *cur, dims)
    if f0.empty or f1.empty:
        raise ValueError(f"Немає даних для одного з періодів (baseline: {len(f0)} рядків, current: {len(f1)} рядків).")
    T0, T1 = _total(f0, kind), _total(f1, kind)
    totals = {"baseline": T0, "current": T1, "delta": T1 - T0, "relative_change": (T1 - T0) / T0 if T0 else np.nan,
              "n_baseline": int(f0["den"].sum()), "n_current": int(f1["den"].sum())}

    warnings, obs_end = [], observation_end(tables)
    if cur[1] > obs_end:
        warnings.append(f"Поточний період закінчується після останньої дати в даних ({obs_end:%Y-%m-%d}), тож він неповний.")
    if kind == "ratio":
        imm = 1 - f1["mature"].mean()
        if imm > 0:
            warnings.append(f"{imm * 100:.0f}% користувачів поточного періоду ще не прожили вікно метрики, "
                            "тому значення занижене (right-censoring).")

    tabs, dims_payload = {}, {}
    for d in dims:
        t = decompose(f0, f1, d, kind)
        tabs[d] = t
        shown = t[(t.get("n_0", t["value_0"]) >= min_segment) | (t.get("n_1", t["value_1"]) >= min_segment)].head(6)
        new = t[(t.get("n_0", t["value_0"]) == 0) & (t.get("n_1", t["value_1"]) >= min_segment)].index.tolist()
        keep = [c for c in ["n_0", "n_1", "value_0", "value_1", "share_0", "share_1", "rate_effect_pp", "mix_effect_pp", "effect",
                            "contribution_share", "contribution_vs_weight"] if c in t]
        dims_payload[d] = {
            "concentration": concentration(t, T1 - T0, kind),
            "top_segments": to_jsonable(shown[keep].reset_index().to_dict("records")),
            "new_segments_in_current_period": new,
        }
    payload = to_jsonable({
        "metric": metric, "metric_definition": spec["desc"], "metric_kind": kind,
        "baseline_period": [f"{base[0]:%Y-%m-%d}", f"{base[1]:%Y-%m-%d}"],
        "current_period": [f"{cur[0]:%Y-%m-%d}", f"{cur[1]:%Y-%m-%d}"],
        "totals": totals, "dimensions": dims_payload, "warnings": warnings,
    })
    payload = _round(payload)
    expl = fc = None
    if llm is not None:
        user = prompts.ANOMALY_USER.format(context=context or "Subscription app.", decomposition_json=json.dumps(payload, ensure_ascii=False),
                                           metric=metric, baseline=payload["baseline_period"], current=payload["current_period"])
        expl = llm.structured(system=prompts.ANOMALY_SYSTEM, user=user, schema=AnomalyExplanation, task=f"anomaly:{metric}")
        nums = flatten_numbers(payload)
        key = flatten_numbers(payload["totals"]) + flatten_numbers([d["top_segments"][:3] for d in dims_payload.values()])
        fc = check_text(expl.model_dump_json(), nums, derive_from=key)
    return AnomalyResult(metric, base, cur, totals, tabs, payload, expl, fc)


def detect_anomalies(series: pd.Series, window: int = 28, threshold: float = 3.5) -> pd.DataFrame:
    """Робастний z-score (медіана/MAD у ковзному вікні): дні з аномальними значеннями."""
    med = series.rolling(window, center=True, min_periods=window // 2).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=window // 2).median()
    z = 0.6745 * (series - med) / mad.replace(0, np.nan)
    out = pd.DataFrame({"value": series, "rolling_median": med, "robust_z": z})
    return out[out["robust_z"].abs() >= threshold].sort_values("robust_z", key=abs, ascending=False)


def metric_by_week(metric: str, mart: pd.DataFrame, tables: dict) -> pd.Series:
    """Тижнева динаміка метрики (для графіка та вибору періоду)."""
    spec = METRICS[metric]
    if metric in ("registrations", "trial_rate", "paid_rate", "retention_d7"):
        g = mart.groupby("registration_week")
        if spec["kind"] == "ratio":
            m = mart[mart[spec["mature"]]]
            return m.groupby("registration_week")[spec["col"]].mean().rename(metric)
        return g.size().rename(metric)
    if metric == "revenue":
        s = tables["subscriptions"]
        s = s[s["payment_status"] == "paid"]
        return s.groupby(s["start_date"].dt.to_period("W").dt.start_time)["amount_usd"].sum().rename(metric)
    ev = tables["events"]
    return ev.groupby(ev["event_timestamp"].dt.to_period("W").dt.start_time)["user_id"].nunique().rename(metric)
