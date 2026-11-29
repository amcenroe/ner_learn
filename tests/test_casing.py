"""Uji alat bantu mismatch kapital."""

import unittest

from src.casing import case_profile, compare, lower_tokens, tokens_profile


class TestLowerTokens(unittest.TestCase):
    def test_lowercases_without_touching_length(self):
        toks = ["Budi", "Santoso", "NIK", "1234"]
        self.assertEqual(lower_tokens(toks), ["budi", "santoso", "nik", "1234"])
        self.assertEqual(len(lower_tokens(toks)), len(toks))

    def test_idempotent(self):
        toks = ["budi", "santoso"]
        self.assertEqual(lower_tokens(lower_tokens(toks)), lower_tokens(toks))


class TestCaseProfile(unittest.TestCase):
    def test_cased_text(self):
        p = case_profile(["Budi pergi ke Jakarta ."])
        self.assertEqual(p["tokens"], 5)
        self.assertAlmostEqual(p["cap_token_ratio"], 0.4)

    def test_lowercase_text(self):
        p = case_profile(["budi pergi ke jakarta ."])
        self.assertEqual(p["cap_token_ratio"], 0.0)
        self.assertEqual(p["upper_char_ratio"], 0.0)

    def test_empty(self):
        p = case_profile([])
        self.assertEqual(p["tokens"], 0)
        self.assertEqual(p["cap_token_ratio"], 0.0)

    def test_digits_do_not_count_as_letters(self):
        p = case_profile(["0812 3456"])
        self.assertEqual(p["upper_char_ratio"], 0.0)

    def test_tokens_profile_matches_joined(self):
        a = tokens_profile([["Budi", "pergi"]])
        b = case_profile(["Budi pergi"])
        self.assertEqual(a, b)


class TestCompare(unittest.TestCase):
    def test_warns_on_big_gap(self):
        msg = compare(["Budi pergi ke Jakarta ."], ["budi pergi ke jakarta ."])
        self.assertIn("mismatch", msg)
        self.assertIn("--lowercase", msg)

    def test_quiet_when_aligned(self):
        msg = compare(["budi pergi"], ["budi pergi"])
        self.assertNotIn("mismatch 1", msg)


if __name__ == "__main__":
    unittest.main()
