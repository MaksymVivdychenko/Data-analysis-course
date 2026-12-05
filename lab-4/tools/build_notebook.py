"""Генерує demo.ipynb. Запуск: python tools/build_notebook.py, потім
jupyter nbconvert --to notebook --execute --inplace demo.ipynb"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# AI-асистент продуктового аналітика: демо на реальних даних

Датасет із ЛР2: мобільний застосунок з освітнім контентом за підпискою. 3 таблиці, **~46 тис. рядків**:
`users` (4 000), `events` (41 961), `subscriptions` (315), плюс вітрина `user_mart`, яку будує асистент.

Принцип роботи: **числа рахує Pandas, LLM лише інтерпретує**, а кожне число в тексті LLM
автоматично звіряється з даними (fact-check).

| # | Функція | Метод |
|---|---|---|
| 1 | Автоматичний EDA | `a.eda(table)` |
| 2 | Генерація гіпотез | `a.hypotheses(n)` |
| 3 | Natural Language → Pandas | `a.ask(question)` |
| 4 | Пояснення аномалій | `a.explain(metric, current, baseline)` |
| 5 | Executive summary | `a.summary(current, baseline)` |
| 6 | Fact-check чисел (власна) | вбудовано в 1, 2, 4, 5 + `check_text()` |
""")

code("""
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display
from assistant import Assistant, LLMError, metric_by_week, detect_anomalies, daily_metrics, plot_profile, check_text

pd.set_option("display.width", 160)
a = Assistant.from_dir("data")
print(a.llm, "| таблиці:", {k: v.shape for k, v in a.all_tables.items()})

def show(fn, fallback=None):
    \"\"\"Виконати функцію асистента і показати Markdown. Якщо LLM недоступна, показати частину, пораховану Pandas.\"\"\"
    try:
        r = fn()
    except LLMError as e:
        display(Markdown(f"> ⚠️ **LLM недоступна:** {e}"))
        if fallback is None:
            return None
        r = fallback()
    display(Markdown(r.to_markdown()))
    return r
""")

md("""
## 0. Огляд: тижнева динаміка ключових метрик
Конверсії рахуються тільки для «дозрілих» когорт (trial за 14 днів, оплата за 30 днів), інакше останні тижні
виглядають як обвал лише через те, що користувачі ще не встигли сконвертуватися.
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 3.6))
for ax, m in zip(axes, ["registrations", "trial_rate", "paid_rate"]):
    metric_by_week(m, a.mart, a.tables).plot(ax=ax, marker="o", ms=3)
    ax.axvline(pd.Timestamp("2026-06-01"), color="red", ls="--", lw=1)
    ax.set_title(m); ax.set_xlabel("")
fig.tight_layout()
print("Аномальні дні за реєстраціями (robust z-score):")
detect_anomalies(daily_metrics(a.tables)["registrations"])
""")

md("""
## 1. Автоматичний EDA
Профіль (типи, пропуски, розподіли, правила якості) рахує Pandas. LLM отримує профіль у JSON і пише
інтерпретацію: що означають розподіли, звідки беруться проблеми якості, що врахувати в аналізі.
""")

code("""
eda_subs = show(lambda: a.eda("subscriptions"), fallback=lambda: a.eda("subscriptions", use_llm=False))
""")

code("""
eda_users = show(lambda: a.eda("users"), fallback=lambda: a.eda("users", use_llm=False))
plot_profile(a.tables["users"], eda_users.profile);
""")

md("""
## 2. Генерація гіпотез
Pandas будує fact sheet: метрики сегментів проти решти користувачів із z-тестом, тренди, продуктові факти.
LLM обирає гіпотези і посилається на id фактів, а код перевіряє, що числа в тексті беруться саме з цих фактів.
""")

code("""
from assistant.hypotheses import build_fact_sheet
facts = pd.DataFrame(build_fact_sheet(a.mart, a.tables))
print(f"Фактів: {len(facts)}"); facts.head(8)
""")

code("""
hyp = show(lambda: a.hypotheses(n=7))
""")

md("""
## 3. Natural Language → Pandas
LLM бачить лише схему таблиць, а не дані. Тому результат (числа) у відповідь вона вписати не може:
його дає виконаний код. Код перевіряється статично (AST: без імпортів, файлів, dunder-атрибутів)
і виконується на копіях таблиць. Якщо код падає, помилка йде моделі на виправлення.
Останні два питання навмисно некоректні: перевіряємо крайні випадки.
""")

code("""
questions = [
    "Покажи топ-5 країн за виручкою в червні 2026",
    "Яка конверсія з trial у покупку на iOS та Android?",
    "Порівняй D7 retention по маркетингових каналах для когорт травня і червня",
    "Яка погода була в Києві в день найбільшої кількості реєстрацій?",
    "Покажи виручку за грудень 2025",
]
answers = [show(lambda q=q: a.ask(q)) for q in questions]
""")

md("""
## 4. Пояснення аномалії
Питання продакта: *«чого у нас просіли конверсії в червні?»* Асистент розкладає зміну trial rate по каналах,
платформах і країнах на **rate effect** (сегмент став гіршим) і **mix effect** (змінився склад користувачів),
рахує концентрацію і передає LLM лише ці результати.
""")

code("""
anom = show(lambda: a.explain("trial_rate", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31"),
            fallback=lambda: a.explain("trial_rate", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31", use_llm=False))
anom.plot();
""")

code("""
# Для порівняння: зростання реєстрацій у тих самих періодах (count-метрика)
reg = show(lambda: a.explain("registrations", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31"),
           fallback=lambda: a.explain("registrations", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31", use_llm=False))
""")

md("""
## 5. Executive summary
На вході KPI за два періоди (порахований словник) і, за бажанням, висновки інших функцій.
На виході текст для CEO у форматі «що сталося → чому важливо → що робити».
""")

code("""
from assistant import compute_kpis
kpis = compute_kpis(a.mart, a.tables, "2026-06-01:2026-06-30", "2026-05-01:2026-05-31")
findings = [anom.explanation.headline] if anom is not None and anom.explanation else None
summ = show(lambda: a.summary("2026-06-01:2026-06-30", "2026-05-01:2026-05-31", extra_findings=findings))
""")

md("""
## 6. Fact-check (власна функція)
Демонстрація на навмисно «галюцинованому» тексті: число, якого немає в даних, буде позначене.
""")

code("""
k = kpis
allowed = [k["baseline"]["trial_rate_14d"], k["current"]["trial_rate_14d"], k["baseline"]["revenue_usd"], k["current"]["revenue_usd"]]
text = "Trial rate впав з 22.0% до 9.5% (на 12.5 п.п.), а виручка скоротилася на 37% до 1273 USD."
rep = check_text(text, allowed)
print(rep.summary())
pd.DataFrame([c.__dict__ for c in rep.checks])
""")

code("""
print("Статистика LLM:", a.llm.stats)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, ROOT / "demo.ipynb")
print("demo.ipynb written,", len(cells), "cells")
