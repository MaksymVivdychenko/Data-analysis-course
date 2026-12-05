"""Програмна перевірка чисел у тексті LLM (функція №6: захист від галюцинацій).

Ідея: модель отримує готові факти (числа, пораховані Pandas), а після відповіді
ми витягуємо з її тексту всі числа і шукаємо кожне серед дозволених:
* `direct`: число збігається з фактом (з урахуванням округлення і переводу частки в %);
* `derived`: число виходить з двох фактів (різниця, відношення, відносна зміна);
* `unverified`: такого числа в даних немає, отже це кандидат у галюцинації.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Iterable

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{2,4}|\d{1,2}/\d{1,2}/\d{2,4}")
# число з можливими пробілами-розділювачами тисяч і десятковою комою/крапкою
_NUM_RE = re.compile(r"(?<![\w.,])[-−+]?\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?(?![\d])|(?<![\w.,])[-−+]?\d+(?:[.,]\d+)?(?![\d])")


@dataclass
class NumberCheck:
    raw: str
    value: float
    status: str  # direct | derived | unverified
    matched: float | None = None


@dataclass
class FactCheckReport:
    checks: list[NumberCheck] = field(default_factory=list)

    @property
    def unverified(self) -> list[NumberCheck]:
        return [c for c in self.checks if c.status == "unverified"]

    @property
    def ok(self) -> bool:
        return not self.unverified

    def summary(self) -> str:
        n = len(self.checks)
        if n == 0:
            return "Чисел для перевірки немає."
        d = sum(c.status == "direct" for c in self.checks)
        der = sum(c.status == "derived" for c in self.checks)
        bad = self.unverified
        s = f"Перевірено чисел: {n} (прямо з даних: {d}, похідних: {der}, не підтверджено: {len(bad)})"
        if bad:
            s += ". Не підтверджено: " + ", ".join(c.raw for c in bad)
        return s


def extract_numbers(text: str) -> list[tuple[str, float]]:
    text = _DATE_RE.sub(" ", text)
    out = []
    for m in _NUM_RE.finditer(text):
        raw = m.group(0)
        norm = re.sub(r"[   ]", "", raw).replace(",", ".").replace("−", "-")
        try:
            out.append((raw.strip(), float(norm)))
        except ValueError:
            continue
    return out


def _is_trivial(raw: str, v: float) -> bool:
    """Малі цілі (кроки, «топ-5», «3 сегменти») та роки не перевіряємо."""
    if v.is_integer() and 0 <= abs(v) <= 10 and "." not in raw and "," not in raw:
        return True
    return v.is_integer() and 2000 <= v <= 2100


def _candidates(a: float) -> list[float]:
    return [a, a * 100]


def _close(x: float, a: float) -> bool:
    if not math.isfinite(a):
        return False
    x, a = abs(x), abs(a)
    for nd in (0, 1, 2):
        if round(a, nd) == x:
            return True
    return a != 0 and abs(x - a) / a < 0.006


def flatten_numbers(obj) -> list[float]:
    vals: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            vals += flatten_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            vals += flatten_numbers(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)) and obj is not None and math.isfinite(obj):
        vals.append(float(obj))
    return vals


def check_text(text: str, allowed: Iterable[float], derive_from: Iterable[float] | None = None) -> FactCheckReport:
    allowed = list(set(allowed))
    derive = list(set(derive_from if derive_from is not None else allowed))[:80]
    derived: list[float] | None = None
    rep = FactCheckReport()
    for raw, v in extract_numbers(text):
        if _is_trivial(raw, v):
            continue
        hit = next((a for a in allowed for c in _candidates(a) if _close(v, c)), None)
        if hit is not None:
            rep.checks.append(NumberCheck(raw, v, "direct", hit))
            continue
        if derived is None:
            derived = []
            for a, b in itertools.permutations(derive, 2):
                derived.append(a - b)
                if b:
                    derived.append(a / b)
                    derived.append((a - b) / b)
        hit = next((d for d in derived for c in _candidates(d) if _close(v, c)), None)
        rep.checks.append(NumberCheck(raw, v, "derived" if hit is not None else "unverified", hit))
    return rep
