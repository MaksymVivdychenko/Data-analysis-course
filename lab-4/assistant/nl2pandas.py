"""Функція 3: питання природною мовою → видимий Pandas-код → виконання.

* LLM бачить тільки схему таблиць (колонки, типи, приклади значень), а не самі дані.
* Відповідь LLM не містить чисел, бо модель не знає результату. Усі цифри дає виконаний код.
* Код проходить статичну перевірку (AST) і виконується в обмеженому просторі імен.
* Якщо код падає, помилка повертається моделі для виправлення (до `max_repairs` разів).
"""
from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import prompts
from .llm import LLMClient
from .schemas import CodeAnswer

FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "os", "sys", "subprocess",
    "shutil", "pathlib", "importlib", "builtins",
}
FORBIDDEN_ATTR_PREFIXES = ("to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_hdf", "to_feather",
                           "to_json", "to_html", "to_latex", "to_clipboard", "to_markdown", "to_stata", "to_xml",
                           "read_", "eval", "query_raw", "system", "popen")
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n) for n in [
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list", "map",
    "max", "min", "print", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception",
    "ValueError", "KeyError", "TypeError",
]}


class UnsafeCodeError(ValueError):
    pass


def validate_code(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCodeError(f"Синтаксична помилка: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("Імпорти заборонені: pd і np вже доступні.")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise UnsafeCodeError("global/nonlocal заборонені.")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise UnsafeCodeError(f"Заборонене ім'я: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise UnsafeCodeError(f"Доступ до службових атрибутів заборонений: {node.attr}")
            if node.attr.startswith(FORBIDDEN_ATTR_PREFIXES):
                raise UnsafeCodeError(f"Запис/читання файлів заборонені: .{node.attr}")
    assigns_result = any(
        isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
        and any(isinstance(t, ast.Name) and t.id == "result" for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))
        for n in ast.walk(tree)
    )
    if not assigns_result:
        raise UnsafeCodeError("Код має присвоїти відповідь змінній `result`.")


def run_code(code: str, tables: dict[str, pd.DataFrame]):
    validate_code(code)
    ns = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    ns.update({k: v.copy() for k, v in tables.items()})  # копії: код не зіпсує вихідні дані
    exec(compile(code, "<llm-code>", "exec"), ns)  # noqa: S102 — код перевірено validate_code
    if "result" not in ns:
        raise RuntimeError("Після виконання змінна `result` не визначена.")
    return ns["result"]


def describe_schema(tables: dict[str, pd.DataFrame], n_examples: int = 4) -> str:
    lines = []
    for name, df in tables.items():
        lines.append(f"DataFrame `{name}`: {len(df)} rows")
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                ex = f"range {s.min():%Y-%m-%d} .. {s.max():%Y-%m-%d}"
            elif pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
                ex = f"range {s.min():.4g} .. {s.max():.4g}"
            else:
                vals = s.dropna().astype(str).value_counts().head(n_examples).index.tolist()
                ex = f"e.g. {vals}" + (f" ({s.nunique()} unique)" if s.nunique() > n_examples else "")
            na = f", {s.isna().mean():.0%} null" if s.isna().any() else ""
            lines.append(f"  - {c} ({s.dtype}{na}): {ex}")
    return "\n".join(lines)


@dataclass
class Attempt:
    code: str
    error: str | None


@dataclass
class AskResult:
    question: str
    answer: CodeAnswer | None
    result: object = None
    error: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.answer is not None and self.answer.feasible

    def to_markdown(self, max_rows: int = 20) -> str:
        md = [f"## ❓ {self.question}"]
        a = self.answer
        if a is None:
            return "\n".join(md + [f"**Помилка:** {self.error}"])
        if not a.feasible:
            return "\n".join(md + [f"🚫 **Неможливо відповісти на цих даних:** {a.reason_if_not_feasible}"])
        md += [f"**Як зрозумів питання:** {a.interpretation}"]
        if a.assumptions:
            md += ["**Припущення:**"] + [f"- {x}" for x in a.assumptions]
        if len(self.attempts) > 1:
            md += [f"_Спроб: {len(self.attempts)}. Попередня впала з помилкою:_ `{self.attempts[-2].error}`"]
        md += ["", "**Згенерований код:**", "```python", a.code.strip(), "```", f"**Що в результаті:** {a.result_description}", ""]
        if self.error:
            md += [f"❌ **Код не виконався:** `{self.error}`"]
        else:
            md += ["**Результат (обчислено Pandas):**", "", _render_result(self.result, max_rows)]
        return "\n".join(md)


def _render_result(r, max_rows: int) -> str:
    if isinstance(r, pd.Series):
        r = r.to_frame()
    if isinstance(r, pd.DataFrame):
        if r.empty:
            return "_Порожній результат: за заданими умовами даних немає._"
        extra = f"\n\n_…показано {max_rows} з {len(r)} рядків_" if len(r) > max_rows else ""
        return r.head(max_rows).to_markdown(floatfmt=".4g") + extra
    if isinstance(r, (float, np.floating)):
        return f"`{r:.4g}`"
    return f"`{r}`"


def ask(question: str, tables: dict[str, pd.DataFrame], llm: LLMClient, max_repairs: int = 2) -> AskResult:
    t0 = time.perf_counter()
    question = (question or "").strip()
    if not question:
        return AskResult(question, None, error="Порожнє питання.")
    schema = describe_schema(tables)
    out = AskResult(question, None)
    user = prompts.NL2PD_USER.format(schema=schema, question=question)
    for attempt in range(max_repairs + 1):
        ans = llm.structured(system=prompts.NL2PD_SYSTEM, user=user, schema=CodeAnswer, task="nl2pandas")
        out.answer = ans
        if not ans.feasible:
            out.error = None
            break
        try:
            out.result = run_code(ans.code, tables)
            out.error = None
            out.attempts.append(Attempt(ans.code, None))
            break
        except Exception as e:  # помилку показуємо моделі і просимо виправити
            err = f"{type(e).__name__}: {e}"
            out.error = err
            out.attempts.append(Attempt(ans.code, err))
            user = prompts.NL2PD_REPAIR_USER.format(schema=schema, question=question, code=ans.code, error=err[:1500])
    out.seconds = time.perf_counter() - t0
    return out
