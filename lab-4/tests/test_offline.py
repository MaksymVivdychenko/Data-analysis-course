"""Тести без звернень до LLM: обчислення, пісочниця, fact-check, крайні випадки.

Запуск: python -m unittest discover -s tests -v
"""
import unittest
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from assistant import LLMClient, LLMError, build_user_mart, load_tables
from assistant.anomaly import concentration, decompose, explain_metric_change, metric_frame
from assistant.factcheck import check_text, extract_numbers
from assistant.nl2pandas import UnsafeCodeError, ask, run_code, validate_code
from assistant.profiling import profile_dataframe

DATA = Path(__file__).resolve().parent.parent / "data"


class _FakeLLM:
    """Підставна модель: повертає заздалегідь задані відповіді по черзі."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def structured(self, *, system, user, schema, task):
        self.calls.append(user)
        return schema(**self.answers.pop(0))


class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = load_tables(DATA)
        cls.mart = build_user_mart(cls.tables)

    def test_mart_one_row_per_user(self):
        self.assertEqual(len(self.mart), self.tables["users"]["user_id"].nunique())
        self.assertAlmostEqual(self.mart["revenue_usd"].sum(),
                               self.tables["subscriptions"].query("payment_status == 'paid'")["amount_usd"].sum(), places=2)

    def test_ratio_decomposition_sums_to_total_delta(self):
        args = (self.mart, self.tables)
        f0 = metric_frame("trial_rate", *args, pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31"), ["country"])
        f1 = metric_frame("trial_rate", *args, pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30"), ["country"])
        t = decompose(f0, f1, "country", "ratio")
        delta_pp = (f1["num"].mean() - f0["num"].mean()) * 100
        self.assertAlmostEqual(t["effect"].sum(), delta_pp, places=6)

    def test_count_decomposition_sums_to_total_delta(self):
        r = explain_metric_change("registrations", "2026-06-01:2026-06-30", "2026-05-01:2026-05-31",
                                  mart=self.mart, tables=self.tables, llm=None)
        for tab in r.tables_by_dim.values():
            self.assertAlmostEqual(tab["effect"].sum(), r.totals["delta"], places=6)

    def test_breadth_hint(self):
        f0 = pd.DataFrame({"ch": ["a"] * 50 + ["b"] * 50 + ["c"] * 50, "num": 1, "den": 1})
        # локалізовано: росте лише "a"
        f1 = pd.DataFrame({"ch": ["a"] * 150 + ["b"] * 50 + ["c"] * 50, "num": 1, "den": 1})
        t = decompose(f0, f1, "ch", "count")
        self.assertEqual(concentration(t, 100, "count")["breadth_hint"], "localized")
        # широко: усі сегменти ростуть пропорційно, найбільший внесок не означає локалізацію
        f2 = pd.DataFrame({"ch": ["a"] * 100 + ["b"] * 100 + ["c"] * 100, "num": 1, "den": 1})
        t = decompose(f0, f2, "ch", "count")
        self.assertEqual(concentration(t, 150, "count")["breadth_hint"], "broad")

    def test_unknown_metric_and_bad_period(self):
        kw = dict(mart=self.mart, tables=self.tables, llm=None)
        with self.assertRaises(ValueError):
            explain_metric_change("happiness", "2026-06-01:2026-06-30", **kw)
        with self.assertRaises(ValueError):
            explain_metric_change("registrations", "2026-06-30:2026-06-01", **kw)
        with self.assertRaises(ValueError):  # період поза даними
            explain_metric_change("registrations", "2030-01-01:2030-01-31", **kw)


class TestSandbox(unittest.TestCase):
    def test_blocks_dangerous_code(self):
        for code in ["import os\nresult=1", "result = open('x').read()", "result = df.to_csv('x')",
                     "result = ().__class__.__bases__", "result = eval('1')", "x = 1", "result = pd.read_csv('a.csv')"]:
            with self.assertRaises(UnsafeCodeError, msg=code):
                validate_code(code)

    def test_runs_on_copies(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        r = run_code("users['a'] = 0\nresult = users['a'].sum()", {"users": df})
        self.assertEqual(r, 0)
        self.assertEqual(df["a"].sum(), 6)  # оригінал не змінився

    def test_ask_repairs_failing_code(self):
        llm = _FakeLLM([
            dict(feasible=True, reason_if_not_feasible="", interpretation="i", assumptions=[], code="result = users['nope'].sum()",
                 result_description="d"),
            dict(feasible=True, reason_if_not_feasible="", interpretation="i", assumptions=[], code="result = users['a'].sum()",
                 result_description="d"),
        ])
        r = ask("сума a", {"users": pd.DataFrame({"a": [1, 2]})}, llm)
        self.assertTrue(r.ok)
        self.assertEqual(r.result, 3)
        self.assertEqual(len(r.attempts), 2)
        self.assertIn("KeyError", llm.calls[1])  # помилка передана моделі

    def test_ask_infeasible_and_empty(self):
        llm = _FakeLLM([dict(feasible=False, reason_if_not_feasible="немає даних про погоду", interpretation="", assumptions=[],
                             code="", result_description="")])
        r = ask("Яка погода на Марсі?", {"users": pd.DataFrame({"a": [1]})}, llm)
        self.assertFalse(r.ok)
        self.assertIn("Неможливо", r.to_markdown())
        self.assertIsNotNone(ask("   ", {}, llm).error)


class TestFactCheck(unittest.TestCase):
    def test_extract(self):
        nums = [v for _, v in extract_numbers("Конверсія впала з 22,1% до 9.5% (1 275 користувачів) 2026-06-01, D7")]
        self.assertEqual(nums, [22.1, 9.5, 1275.0])

    def test_direct_percent_and_derived(self):
        rep = check_text("Trial rate впав з 22.0% до 9.5%, тобто на 12.5 п.п.", [0.2205, 0.0952], derive_from=[0.2205, 0.0952])
        self.assertEqual([c.status for c in rep.checks], ["direct", "direct", "derived"])

    def test_flags_hallucination(self):
        rep = check_text("Виручка зросла на 37.4%", [1608.2, 1273.41])
        self.assertFalse(rep.ok)
        self.assertEqual(rep.unverified[0].value, 37.4)


class TestProfilingEdgeCases(unittest.TestCase):
    def test_empty_dataframe(self):
        p = profile_dataframe(pd.DataFrame(), "empty")
        self.assertEqual(p["n_rows"], 0)
        self.assertEqual(p["quality_flags"][0]["rule"], "empty_dataset")

    def test_flags(self):
        df = pd.DataFrame({"x": [1, -5, None, 3] * 10, "c": ["a", "A ", "Unknown", "a"] * 10})
        rules = {f["rule"] for f in profile_dataframe(df)["quality_flags"]}
        self.assertTrue({"negative_values", "missing", "placeholder_values", "inconsistent_labels"} <= rules)


class TestOfflineProvider(unittest.TestCase):
    def test_offline_without_cache_raises(self):
        class S(BaseModel):
            x: int

        with self.assertRaises(LLMError):
            LLMClient(provider="offline").structured(system="s", user="unique-uncached-prompt-123", schema=S, task="t")


if __name__ == "__main__":
    unittest.main()
