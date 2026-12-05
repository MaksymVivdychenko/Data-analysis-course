"""Завантаження датасету та побудова аналітичної вітрини на рівні користувача.

Всі числа рахуються тут, у Pandas. LLM їх ніколи не обчислює.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TABLE_FILES = {
    "users": ("users_cleaned.csv", ["registration_date"]),
    "events": ("events_cleaned.csv", ["event_timestamp", "event_date"]),
    "subscriptions": ("subscriptions_cleaned.csv", ["start_date", "end_date"]),
}

TRIAL_WINDOW_DAYS = 14
RETENTION_WINDOW = (1, 7)  # D1–D7: повернувся (open_app) у дні 1..7 після реєстрації


def load_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    tables = {}
    for name, (fname, dates) in TABLE_FILES.items():
        path = data_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Не знайдено {path}")
        tables[name] = pd.read_csv(path, parse_dates=dates)
    return tables


def observation_end(tables: dict[str, pd.DataFrame]) -> pd.Timestamp:
    """Остання дата, за яку є дані: межа, після якої когорти ще «не дозріли»."""
    return tables["events"]["event_timestamp"].max().normalize()


def build_user_mart(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Одна строка = один користувач: атрибути, воронка, активність, гроші.

    Конверсії рахуються у фіксованому вікні від реєстрації (trial за 14 днів),
    а прапорець `mature_*` показує, чи встигла когорта прожити це вікно. Без нього
    останні тижні виглядають як «обвал» конверсії, хоча користувачі просто ще не встигли.
    """
    users = tables["users"].copy()
    events = tables["events"]
    subs = tables["subscriptions"]
    obs_end = observation_end(tables)

    ev = events.merge(users[["user_id", "registration_date"]], on="user_id", how="inner")
    ev["day"] = (ev["event_timestamp"].dt.normalize() - ev["registration_date"]).dt.days

    g = ev.groupby("user_id")
    act = pd.DataFrame(
        {
            "n_events": g.size(),
            "n_app_opens": g["event_name"].apply(lambda s: (s == "open_app").sum()),
            "n_content_views": g["event_name"].apply(lambda s: (s == "view_content").sum()),
            "active_days": g["event_timestamp"].apply(lambda s: s.dt.normalize().nunique()),
            "last_event": g["event_timestamp"].max(),
        }
    )
    lo, hi = RETENTION_WINDOW
    opens = ev[(ev["event_name"] == "open_app") & ev["day"].between(lo, hi)]
    trial = ev[ev["event_name"] == "start_trial"].groupby("user_id")["day"].min()
    cancel = ev[ev["event_name"] == "cancel_subscription"].groupby("user_id").size()

    paid = subs[subs["payment_status"] == "paid"]
    sub_agg = paid.groupby("user_id").agg(
        revenue_usd=("amount_usd", "sum"),
        plan_type=("plan_type", "first"),
        first_payment=("start_date", "min"),
    )

    m = users.set_index("user_id").join(act).join(sub_agg)
    m["registration_week"] = m["registration_date"].dt.to_period("W").dt.start_time
    m["registration_month"] = m["registration_date"].dt.to_period("M").astype(str)
    m["trial_day"] = trial
    m["trial_14d"] = m["trial_day"].le(TRIAL_WINDOW_DAYS)
    m["paid"] = m["revenue_usd"].notna()
    m["retained_d7"] = m.index.isin(opens["user_id"].unique())
    m["cancelled"] = m.index.isin(cancel.index)
    m["revenue_usd"] = m["revenue_usd"].fillna(0.0)
    m["plan_type"] = m["plan_type"].fillna("none")
    for c in ["n_events", "n_app_opens", "n_content_views", "active_days"]:
        m[c] = m[c].fillna(0).astype(int)
    days_observed = (obs_end - m["registration_date"]).dt.days
    m["mature_7d"] = days_observed >= RETENTION_WINDOW[1]
    m["mature_14d"] = days_observed >= TRIAL_WINDOW_DAYS
    m["mature_30d"] = days_observed >= 30
    return m.reset_index()


def daily_metrics(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ev, users, subs = tables["events"], tables["users"], tables["subscriptions"]
    day = ev["event_timestamp"].dt.normalize()
    d = pd.DataFrame(
        {
            "active_users": ev.groupby(day)["user_id"].nunique(),
            "events": ev.groupby(day).size(),
            "trials": ev[ev["event_name"] == "start_trial"].groupby(day[ev["event_name"] == "start_trial"]).size(),
        }
    )
    d["registrations"] = users.groupby("registration_date").size()
    paid = subs[subs["payment_status"] == "paid"]
    d["purchases"] = paid.groupby("start_date").size()
    d["revenue_usd"] = paid.groupby("start_date")["amount_usd"].sum()
    d.index.name = "date"
    return d.fillna(0).sort_index()


def to_jsonable(obj):
    """Перетворити numpy/pandas-значення на звичайні типи Python для JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if obj is pd.NaT:
        return None
    return obj
