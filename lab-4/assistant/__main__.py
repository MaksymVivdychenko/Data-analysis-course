"""CLI: python -m assistant <команда> ...

Приклади:
  python -m assistant eda users
  python -m assistant ask "Топ-5 країн за виручкою"
  python -m assistant hypotheses -n 7
  python -m assistant explain trial_rate --current 2026-06-01:2026-06-30 --baseline 2026-05-01:2026-05-31
  python -m assistant summary --current 2026-06-01:2026-06-30 --baseline 2026-05-01:2026-05-31
  python -m assistant eda path/to/any.csv      # EDA для довільного CSV
  python -m assistant ping                     # один мінімальний запит: перевірка ключа і моделі
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m assistant", description="AI-асистент продуктового аналітика")
    p.add_argument("--data", default=None, help="папка з users/events/subscriptions_cleaned.csv")
    p.add_argument("--provider", default=None, help="gemini | offline (за замовчуванням з .env)")
    p.add_argument("--no-cache", action="store_true", help="не використовувати кеш відповідей LLM")
    p.add_argument("--out", default=None, help="зберегти Markdown-звіт у файл")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eda", help="автоматичний EDA таблиці або CSV-файлу")
    e.add_argument("table", help="users | events | subscriptions | user_mart | шлях до .csv")
    e.add_argument("--no-llm", action="store_true")

    a = sub.add_parser("ask", help="питання природною мовою → Pandas-код → результат")
    a.add_argument("question")

    h = sub.add_parser("hypotheses", help="згенерувати гіпотези з цифрами")
    h.add_argument("-n", type=int, default=7)

    x = sub.add_parser("explain", help="пояснити зміну метрики між періодами")
    x.add_argument("metric")
    x.add_argument("--current", required=True, help="YYYY-MM-DD:YYYY-MM-DD")
    x.add_argument("--baseline", default=None, help="за замовчуванням попередній період такої ж довжини")

    s = sub.add_parser("summary", help="executive summary за два періоди")
    s.add_argument("--current", required=True)
    s.add_argument("--baseline", required=True)

    sub.add_parser("ping", help="один мінімальний запит до LLM: перевірити, що ключ і модель працюють")

    args = p.parse_args(argv)
    if args.cmd == "ping":
        return _ping(args.provider)

    from . import Assistant, LLMClient, LLMError, auto_eda

    llm = LLMClient(provider=args.provider, use_cache=not args.no_cache)
    try:
        if args.cmd == "eda" and args.table.lower().endswith(".csv"):
            path = Path(args.table)
            df = pd.read_csv(path)
            md = auto_eda(df, path.name, None if args.no_llm else llm).to_markdown()
        else:
            asst = Assistant.from_dir(args.data, llm=llm)
            if args.cmd == "eda":
                if args.table not in asst.all_tables:
                    p.error(f"Невідома таблиця '{args.table}'. Доступні: {', '.join(asst.all_tables)} або шлях до CSV")
                md = asst.eda(args.table, use_llm=not args.no_llm).to_markdown()
            elif args.cmd == "ask":
                md = asst.ask(args.question).to_markdown()
            elif args.cmd == "hypotheses":
                md = asst.hypotheses(args.n).to_markdown()
            elif args.cmd == "explain":
                md = asst.explain(args.metric, args.current, args.baseline).to_markdown()
            else:
                md = asst.summary(args.current, args.baseline).to_markdown()
    except (LLMError, ValueError, FileNotFoundError) as err:
        print(f"Помилка: {err}", file=sys.stderr)
        return 1
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    return 0


def _ping(provider) -> int:
    """Найпростіший виклик моделі (без кешу): кілька токенів, не витрачає помітної квоти."""
    import time

    from pydantic import BaseModel

    from . import LLMClient, LLMError

    class Pong(BaseModel):
        reply: str

    llm = LLMClient(provider=provider, use_cache=False)
    print(f"Провайдер: {llm.provider}, модель: {llm.model}")
    t0 = time.perf_counter()
    try:
        r = llm.structured(system="Answer in {language}, in at most five words.",
                           user="Confirm that you are working.", schema=Pong, task="ping")
    except LLMError as err:
        print(f"Помилка: {err}", file=sys.stderr)
        return 1
    print(f"Відповідь моделі: {r.reply}")
    print(f"Час відповіді: {time.perf_counter() - t0:.1f} с. Ключ і модель працюють.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
