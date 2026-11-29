"""Uji resolusi tumpang tindih dan penyamaran."""

import unittest

from src.mask import audit, mask_text, unmask
from src.regex_pii import redact_structured
from src.spans import Span, merge_adjacent, resolve_overlaps


class TestResolveOverlaps(unittest.TestCase):
    def test_regex_beats_model(self):
        spans = [Span(0, 10, "PER", "model"), Span(0, 16, "NIK", "regex")]
        kept = resolve_overlaps(spans)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].label, "NIK")

    def test_longer_wins_on_equal_priority(self):
        spans = [Span(0, 4, "PER"), Span(0, 9, "ADDR")]
        self.assertEqual(resolve_overlaps(spans)[0].label, "ADDR")

    def test_non_overlapping_all_kept(self):
        spans = [Span(0, 4, "PER"), Span(6, 10, "LOC")]
        self.assertEqual(len(resolve_overlaps(spans)), 2)

    def test_sorted_output(self):
        spans = [Span(10, 14, "LOC"), Span(0, 4, "PER")]
        kept = resolve_overlaps(spans)
        self.assertEqual([s.start for s in kept], [0, 10])

    def test_merge_adjacent_same_label(self):
        spans = [Span(0, 4, "PER"), Span(5, 9, "PER")]
        merged = merge_adjacent(spans, gap=1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].end, 9)

    def test_invalid_span_rejected(self):
        with self.assertRaises(ValueError):
            Span(5, 5, "PER")


class TestMasking(unittest.TestCase):
    text = "Nama saya Budi, NIK 3204012509900001, HP 081234567890."

    def _spans(self):
        return [Span(10, 14, "PER", "model"),
                Span(20, 36, "NIK", "regex"),
                Span(41, 53, "PHONE", "regex")]

    def test_typed(self):
        out, _ = mask_text(self.text, self._spans(), style="typed")
        self.assertEqual(out, "Nama saya <PER>, NIK <NIK>, HP <PHONE>.")

    def test_numbered(self):
        out, _ = mask_text(self.text, self._spans(), style="numbered")
        self.assertIn("<PER_1>", out)
        self.assertIn("<NIK_1>", out)

    def test_numbered_consistent_for_same_entity(self):
        text = "Budi dan Budi lagi"
        spans = [Span(0, 4, "PER"), Span(9, 13, "PER")]
        out, _ = mask_text(text, spans, style="numbered")
        self.assertEqual(out, "<PER_1> dan <PER_1> lagi")

    def test_partial_keeps_last_four(self):
        out, _ = mask_text(self.text, self._spans(), style="partial")
        self.assertIn("****0001", out)
        self.assertNotIn("3204012509900001", out)

    def test_mapping_and_unmask_roundtrip(self):
        out, mapping = mask_text(self.text, self._spans(), style="typed")
        self.assertEqual(unmask(out, mapping), self.text)

    def test_no_spans_unchanged(self):
        out, mapping = mask_text(self.text, [])
        self.assertEqual(out, self.text)
        self.assertEqual(mapping, {})

    def test_overlapping_spans_do_not_corrupt(self):
        spans = [Span(10, 14, "PER", "model"), Span(12, 16, "ADDR", "model")]
        out, _ = mask_text(self.text, spans)
        self.assertIn("<", out)

    def test_bad_style_raises(self):
        with self.assertRaises(ValueError):
            mask_text(self.text, [], style="blur")


class TestAudit(unittest.TestCase):
    def test_counts(self):
        spans = [Span(0, 4, "PER"), Span(5, 9, "PER"), Span(10, 14, "LOC")]
        self.assertEqual(audit("dummy", spans), {"PER": 2, "LOC": 1})


class TestRegexRedact(unittest.TestCase):
    def test_redacts_nik_and_phone(self):
        out = redact_structured("NIK 3204012509900001 HP 081234567890")
        self.assertEqual(out, "NIK <NIK> HP <PHONE>")


if __name__ == "__main__":
    unittest.main()
