"""Uji metrik evaluasi (entity-level + leakage rate)."""

import unittest

from src.evaluate import PRF, entity_prf, evaluate_all, leakage_rate, report
from src.labels import ENTITY_TYPES
from src.spans import Span


class TestEntityPRF(unittest.TestCase):
    def test_perfect(self):
        gold = [Span(0, 4, "PER"), Span(10, 26, "NIK")]
        self.assertEqual(entity_prf(gold, gold).f1, 1.0)

    def test_strict_boundary_mismatch_counts_wrong(self):
        gold = [Span(10, 26, "NIK")]
        pred = [Span(10, 25, "NIK")]   # kurang satu digit
        m = entity_prf(gold, pred)
        self.assertEqual((m.tp, m.fp, m.fn), (0, 1, 1))
        self.assertEqual(m.f1, 0.0)

    def test_label_mismatch_counts_wrong(self):
        gold = [Span(0, 4, "PER")]
        pred = [Span(0, 4, "LOC")]
        m = entity_prf(gold, pred)
        self.assertEqual((m.tp, m.fp, m.fn), (0, 1, 1))

    def test_partial_scores(self):
        gold = [Span(0, 4, "PER"), Span(10, 26, "NIK")]
        pred = [Span(0, 4, "PER")]
        m = entity_prf(gold, pred)
        self.assertEqual(m.tp, 1)
        self.assertEqual(m.fn, 1)
        self.assertEqual(m.precision, 1.0)
        self.assertEqual(m.recall, 0.5)

    def test_empty(self):
        self.assertEqual(PRF().f1, 0.0)


class TestLeakage(unittest.TestCase):
    def test_no_leak_when_covered(self):
        gold = [Span(10, 26, "NIK")]
        pred = [Span(10, 26, "NIK")]
        self.assertEqual(leakage_rate(gold, pred), 0.0)

    def test_leak_when_missing(self):
        gold = [Span(10, 26, "NIK")]
        self.assertEqual(leakage_rate(gold, []), 1.0)

    def test_partial_cover_counts_as_leak(self):
        # Model hanya menangkap sebagian nomor -> tetap bocor.
        gold = [Span(10, 26, "NIK")]
        pred = [Span(10, 20, "NIK")]
        self.assertEqual(leakage_rate(gold, pred), 1.0)

    def test_high_cover_counts_as_covered(self):
        gold = [Span(10, 26, "NIK")]
        pred = [Span(10, 25, "NIK")]   # 15/16 = 0.94 >= 0.8
        self.assertEqual(leakage_rate(gold, pred), 0.0)

    def test_wrong_label_is_leak(self):
        gold = [Span(10, 26, "NIK")]
        pred = [Span(10, 26, "BANKACC")]
        self.assertEqual(leakage_rate(gold, pred), 1.0)

    def test_empty_gold(self):
        self.assertEqual(leakage_rate([], []), 0.0)


class TestReport(unittest.TestCase):
    def test_report_shape(self):
        rows = [
            {"text": "Budi 081234567890",
             "gold": [{"start": 0, "end": 4, "label": "PER"}],
             "pred": [{"start": 0, "end": 4, "label": "PER"}]},
            {"text": "Siti tinggal di Bandung",
             "gold": [{"start": 0, "end": 4, "label": "PER"}],
             "pred": []},
        ]
        res = report(rows, ENTITY_TYPES)
        self.assertIn("overall", res)
        self.assertIn("per_type", res)
        self.assertEqual(res["overall"]["tp"], 1)
        self.assertEqual(res["overall"]["fn"], 1)
        self.assertEqual(res["leakage_rate"], 0.5)
        self.assertIn("PER", res["per_type"])

    def test_evaluate_all_keys(self):
        res = evaluate_all([], [], ENTITY_TYPES)
        self.assertEqual(set(res["per_type"]), set(ENTITY_TYPES))


if __name__ == "__main__":
    unittest.main()
