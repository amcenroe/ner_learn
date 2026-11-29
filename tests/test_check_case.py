"""Uji helper murni pada check_case (tanpa transformers)."""

import unittest

from src.check_case import cased_examples, count_cased, find_cased_in_ids
from src.tokenizer_utils import unk_ratio


class _StubTokenizer:
    """Tokenizer palsu: id -> token, cukup untuk menguji find_cased_in_ids."""

    all_special_tokens = ["[CLS]", "[SEP]", "[PAD]"]

    def __init__(self, mapping):
        self.mapping = mapping

    def convert_ids_to_tokens(self, ids):
        return [self.mapping.get(i) for i in ids]


class TestUnkRatio(unittest.TestCase):
    def test_half(self):
        self.assertEqual(unk_ratio([[1, 2, 3], [1, 1, 4]], 1), 0.5)

    def test_none(self):
        self.assertEqual(unk_ratio([[5, 6]], 1), 0.0)

    def test_all_unk_is_flagged(self):
        # inilah kondisi yang membuat training 5 epoch sia-sia
        self.assertEqual(unk_ratio([[1, 1, 1]], 1), 1.0)

    def test_empty(self):
        self.assertEqual(unk_ratio([], 1), 0.0)


class TestCountCased(unittest.TestCase):
    def test_counts_tokens_with_uppercase(self):
        self.assertEqual(count_cased(["Budi", "pergi", "Jakarta", "ke"]), 2)

    def test_ignores_digits(self):
        self.assertEqual(count_cased(["0812", "3456"]), 0)

    def test_mixed_token_counts(self):
        self.assertEqual(count_cased(["iPhone", "biasa"]), 1)

    def test_empty(self):
        self.assertEqual(count_cased([]), 0)


class TestCasedExamples(unittest.TestCase):
    def test_limits(self):
        toks = ["A", "B", "C", "D", "lower"]
        self.assertEqual(cased_examples(toks, n=2), ["A", "B"])

    def test_none_found(self):
        self.assertEqual(cased_examples(["a", "b"]), [])


class TestFindCasedInIds(unittest.TestCase):
    def test_detects_cased_tokens(self):
        tok = _StubTokenizer({0: "[CLS]", 1: "budi", 2: "Jakarta", 3: "[SEP]"})
        self.assertEqual(find_cased_in_ids(tok, [[0, 1, 2, 3]]), ["Jakarta"])

    def test_skips_special_tokens(self):
        tok = _StubTokenizer({0: "[CLS]", 1: "budi", 2: "[SEP]", 3: "[PAD]"})
        self.assertEqual(find_cased_in_ids(tok, [[0, 1, 2, 3]]), [])

    def test_ignores_none(self):
        tok = _StubTokenizer({1: "budi"})
        self.assertEqual(find_cased_in_ids(tok, [[0, 1, 99]]), [])

    def test_respects_limit(self):
        tok = _StubTokenizer({i: "Abc" for i in range(10)})
        self.assertEqual(len(find_cased_in_ids(tok, [list(range(10))], limit=3)), 3)


if __name__ == "__main__":
    unittest.main()
