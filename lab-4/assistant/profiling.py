"""Детермінований профіль датафрейму (Pandas): основа для автоматичного EDA.

Тут рахуються всі числа і правила якості даних. LLM отримує тільки цей профіль.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .data import to_jsonable

PLACEHOLDERS = {"unknown", "none", "null", "nan", "n/a", "na", "-", "", "undefined", "other"}


def _infer_kind(s: pd.Series, name: str) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nunique = s.nunique(dropna=True)
    if pd.api.types.is_numeric_dtype(s):
        if re.search(r"(^|_)id$", name.lower()) or (
            pd.api.types.is_integer_dtype(s) and nunique > 0.95 * s.notna().sum() and nunique > 50
        ):
            return "identifier"
        return "numeric"
    sample = s.dropna().astype(str).head(200)
    if len(sample) and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
        return "datetime_text"
    if nunique <= max(50, 0.05 * len(s)):
        return "categorical"
    return "text"


def _numeric_stats(s: pd.Series) -> dict:
    x = s.dropna().astype(float)
    if x.empty:
        return {}
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    out_mask = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    return {
        "min": x.min(), "p01": x.quantile(0.01), "median": x.median(), "mean": x.mean(),
        "p99": x.quantile(0.99), "max": x.max(), "std": x.std(),
        "skew": x.skew() if len(x) > 2 else None,
        "zeros": int((x == 0).sum()), "negatives": int((x < 0).sum()),
        "iqr_outliers": int(out_mask.sum()), "iqr_outliers_pct": out_mask.mean() * 100,
        "top_values": {str(k): int(v) for k, v in x.value_counts().head(5).items()},
    }


def _categorical_stats(s: pd.Series, top: int) -> dict:
    vc = s.astype("string").value_counts(dropna=True)
    n = s.notna().sum()
    stripped = s.dropna().astype(str).str.strip().str.lower()
    variants = stripped.groupby(stripped).apply(lambda g: g.index.size)
    placeholders = {v: int(c) for v, c in vc.items() if str(v).strip().lower() in PLACEHOLDERS}
    raw_unique = s.dropna().astype(str).nunique()
    return {
        "top_values": [{"value": str(k), "count": int(v), "share_pct": v / n * 100} for k, v in vc.head(top).items()],
        "other_values_count": int(max(len(vc) - top, 0)),
        "placeholder_values": placeholders,
        "case_or_whitespace_duplicates": int(raw_unique - len(variants)),
        "top_share_pct": (vc.iloc[0] / n * 100) if n else None,
    }


def _datetime_stats(s: pd.Series, ref_max: pd.Timestamp | None) -> dict:
    x = pd.to_datetime(s, errors="coerce").dropna()
    if x.empty:
        return {}
    by_month = x.dt.to_period("M").value_counts().sort_index()
    out = {
        "min": x.min(), "max": x.max(), "span_days": (x.max() - x.min()).days,
        "rows_per_month": {str(k): int(v) for k, v in by_month.items()},
        "weekday_share_pct": {k: v * 100 for k, v in x.dt.day_name().value_counts(normalize=True).items()},
    }
    if len(by_month) >= 3:
        mean = by_month.iloc[:-1].mean()  # останній місяць часто неповний
        out["months_above_1_5x_mean"] = [str(k) for k, v in by_month.items() if v > 1.5 * mean]
        out["last_month_is_partial"] = bool(x.max().day < 28)
    if ref_max is not None:
        out["values_after_reference_date"] = int((x > ref_max).sum())
    return out


def profile_dataframe(df: pd.DataFrame, name: str = "dataset", top: int = 8, reference_date=None) -> dict:
    if df is None or df.empty:
        return {"name": name, "n_rows": 0, "n_cols": 0 if df is None else df.shape[1], "columns": [], "quality_flags": [
            {"severity": "high", "column": None, "rule": "empty_dataset", "detail": "Датасет порожній: аналіз неможливий."}
        ]}
    ref = pd.Timestamp(reference_date) if reference_date is not None else None
    cols, flags = [], []
    n = len(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in df.columns:
            s = df[c]
            kind = _infer_kind(s, c)
            miss = int(s.isna().sum())
            info = {
                "column": c, "dtype": str(s.dtype), "kind": kind,
                "missing": miss, "missing_pct": miss / n * 100,
                "n_unique": int(s.nunique(dropna=True)),
            }
            if kind == "numeric":
                info["stats"] = _numeric_stats(s)
            elif kind in ("categorical", "boolean"):
                info["stats"] = _categorical_stats(s, top)
            elif kind in ("datetime", "datetime_text"):
                info["stats"] = _datetime_stats(s, ref)
            elif kind == "text":
                info["stats"] = {"examples": s.dropna().astype(str).drop_duplicates().head(5).tolist(),
                                 "avg_length": s.dropna().astype(str).str.len().mean()}
            cols.append(info)
            flags += _flags_for(info, n)
    dup = int(df.duplicated().sum())
    if dup:
        flags.append({"severity": "medium", "column": None, "rule": "duplicate_rows",
                      "detail": f"{dup} повністю однакових рядків ({dup / n * 100:.2f}%)."})
    return to_jsonable({
        "name": name, "n_rows": n, "n_cols": df.shape[1],
        "memory_mb": df.memory_usage(deep=True).sum() / 2**20,
        "duplicate_rows": dup, "columns": cols, "quality_flags": flags,
    })


def _flags_for(info: dict, n: int) -> list[dict]:
    c, st, out = info["column"], info.get("stats", {}), []
    mp = info["missing_pct"]
    if mp >= 30:
        out.append({"severity": "high", "column": c, "rule": "many_missing", "detail": f"{mp:.1f}% пропусків."})
    elif mp >= 5:
        out.append({"severity": "medium", "column": c, "rule": "missing", "detail": f"{mp:.1f}% пропусків."})
    if info["n_unique"] <= 1 and n > 1:
        out.append({"severity": "medium", "column": c, "rule": "constant", "detail": "Колонка має одне значення."})
    if info["kind"] == "numeric" and st:
        if st["negatives"]:
            out.append({"severity": "medium", "column": c, "rule": "negative_values",
                        "detail": f"{st['negatives']} від'ємних значень (min={st['min']:.2f})."})
        if st["iqr_outliers_pct"] > 1:
            out.append({"severity": "low", "column": c, "rule": "outliers",
                        "detail": f"{st['iqr_outliers']} викидів за правилом 1.5·IQR ({st['iqr_outliers_pct']:.1f}%)."})
    if info["kind"] == "categorical" and st:
        ph = st["placeholder_values"]
        if ph:
            tot = sum(ph.values())
            out.append({"severity": "medium" if tot / n > 0.02 else "low", "column": c, "rule": "placeholder_values",
                        "detail": f"Значення-заглушки {ph} у {tot} рядках ({tot / n * 100:.1f}%)."})
        if st["case_or_whitespace_duplicates"]:
            out.append({"severity": "medium", "column": c, "rule": "inconsistent_labels",
                        "detail": f"{st['case_or_whitespace_duplicates']} значень відрізняються лише регістром/пробілами."})
        if st.get("top_share_pct") and st["top_share_pct"] > 95:
            out.append({"severity": "low", "column": c, "rule": "dominant_value",
                        "detail": f"Одне значення займає {st['top_share_pct']:.1f}%."})
    if info["kind"] in ("datetime", "datetime_text") and st:
        if st.get("months_above_1_5x_mean"):
            out.append({"severity": "medium", "column": c, "rule": "volume_shift",
                        "detail": f"Місяці з обсягом >1.5× середнього: {st['months_above_1_5x_mean']}."})
        if st.get("last_month_is_partial"):
            out.append({"severity": "low", "column": c, "rule": "partial_period",
                        "detail": f"Останній місяць неповний (дані до {st['max']})."})
        if st.get("values_after_reference_date"):
            out.append({"severity": "high", "column": c, "rule": "future_dates",
                        "detail": f"{st['values_after_reference_date']} дат після кінця періоду спостереження."})
    return out
