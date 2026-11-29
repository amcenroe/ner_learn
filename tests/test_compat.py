"""Uji adaptor argumen antar versi transformers."""

import unittest

from src.compat import adapt_training_kwargs, estimate_total_steps, summarise


class TestPickKey(unittest.TestCase):
    def test_prefers_first_supported(self):
        from src.compat import pick_key
        self.assertEqual(
            pick_key({"evaluation_strategy"}, "eval_strategy", "evaluation_strategy"),
            "evaluation_strategy")

    def test_none_when_absent(self):
        from src.compat import pick_key
        self.assertIsNone(pick_key({"x"}, "eval_strategy"))


class TestAdapt(unittest.TestCase):
    def test_passes_through_supported(self):
        kw, notes = adapt_training_kwargs({"learning_rate": 5e-5}, {"learning_rate"})
        self.assertEqual(kw, {"learning_rate": 5e-5})
        self.assertEqual(notes, [])

    def test_warmup_ratio_to_steps(self):
        kw, notes = adapt_training_kwargs(
            {"warmup_ratio": 0.1}, {"warmup_steps"}, total_steps=2580)
        self.assertEqual(kw, {"warmup_steps": 258})
        self.assertIn("warmup_steps=258", notes[0])

    def test_warmup_ratio_dropped_only_if_no_warmup_at_all(self):
        kw, notes = adapt_training_kwargs({"warmup_ratio": 0.1}, {"learning_rate"})
        self.assertEqual(kw, {})
        self.assertIn("dibuang", notes[0])

    def test_unsupported_dropped(self):
        kw, notes = adapt_training_kwargs({"foo": 1, "bar": 2}, {"bar"})
        self.assertEqual(kw, {"bar": 2})
        self.assertIn("foo", notes[0])

    def test_keeps_order_independent_of_signature(self):
        kw, _ = adapt_training_kwargs({"a": 1, "b": 2}, {"b", "a"})
        self.assertEqual(kw, {"a": 1, "b": 2})


class TestEstimateSteps(unittest.TestCase):
    def test_matches_manual_calculation(self):
        # 16532 contoh, batch 32, 5 epoch -> 517 langkah/epoch
        self.assertEqual(estimate_total_steps(16532, 32, 5), 2585)

    def test_rounds_up_partial_batch(self):
        self.assertEqual(estimate_total_steps(101, 32, 1), 4)

    def test_minimum_one(self):
        self.assertEqual(estimate_total_steps(0, 32, 1), 1)

    def test_summarise(self):
        self.assertEqual(summarise(["a", "b"]), "[args] a\n[args] b")


if __name__ == "__main__":
    unittest.main()
