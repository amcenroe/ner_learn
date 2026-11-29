"""Uji pipeline end-to-end (tanpa model) dan generator sintetis."""

import unittest

from src.labels import LABEL2ID, ID2LABEL
from src.pipeline import baseline, mask_transcript
from src.synth import generate

# Transkrip seperti keluaran STT: tanpa tanda baca, angka dieja, ada filler.
TRANSCRIPT = (
    "eee nama saya Budi Santoso NIK saya tiga dua nol empat nol satu dua lima "
    "nol sembilan sembilan nol nol nol nol satu nomor hp nol delapan satu dua satu "
    "tiga empat lima enam tujuh delapan"
)


class TestPipelineWithoutModel(unittest.TestCase):
    def test_normalizes_spelled_digits(self):
        result = mask_transcript(TRANSCRIPT)
        self.assertIn("3204012509900001", result.normalized)
        self.assertIn("08121345678", result.normalized)

    def test_masks_structured_pii(self):
        out = baseline(TRANSCRIPT)
        self.assertIn("<NIK>", out)
        self.assertIn("<PHONE>", out)
        self.assertNotIn("3204012509900001", out)
        self.assertNotIn("08121345678", out)

    def test_baseline_leaves_names(self):
        # Ini yang harus ditutup oleh model. Kalau test ini gagal karena nama
        # ikut tersamar, berarti ada yang salah pada regex.
        out = baseline(TRANSCRIPT)
        self.assertIn("Budi Santoso", out)

    def test_no_model_still_returns_mapping(self):
        result = mask_transcript(TRANSCRIPT)
        self.assertIn("<NIK>", result.mapping)
        self.assertEqual(result.mapping["<NIK>"], "3204012509900001")

    def test_partial_style(self):
        out = mask_transcript(TRANSCRIPT, style="partial").text
        self.assertIn("****0001", out)

    def test_text_without_pii_unchanged(self):
        text = "selamat pagi semuanya"
        self.assertEqual(baseline(text), text)

    def test_empty(self):
        self.assertEqual(baseline(""), "")


class TestSyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate(200, seed=7)

    def test_counts(self):
        self.assertEqual(len(self.rows), 200)

    def test_tokens_and_tags_aligned(self):
        for r in self.rows:
            self.assertEqual(len(r["tokens"]), len(r["ner_tags"]))

    def test_tag_ids_valid(self):
        for r in self.rows:
            for t in r["ner_tags"]:
                self.assertIn(t, ID2LABEL)

    def test_spans_inside_text(self):
        for r in self.rows:
            for sp in r["spans"]:
                self.assertGreaterEqual(sp["start"], 0)
                self.assertLess(sp["end"], len(r["text"]) + 1)
                self.assertLess(sp["start"], sp["end"])

    def test_covers_structured_types_nergrit_lacks(self):
        seen = {sp["label"] for r in self.rows for sp in r["spans"]}
        for label in ("NIK", "PHONE", "EMAIL", "BANKACC", "ADDR"):
            self.assertIn(label, seen)

    def test_bio_prefixes_well_formed(self):
        for r in self.rows:
            prev = "O"
            for t in r["ner_tags"]:
                tag = ID2LABEL[t]
                if tag.startswith("I-"):
                    ent = tag[2:]
                    # I- harus mengikuti B- atau I- dari entitas yang sama
                    self.assertIn(prev, (f"B-{ent}", f"I-{ent}"))
                prev = tag

    def test_deterministic_with_seed(self):
        a = generate(20, seed=99)
        b = generate(20, seed=99)
        self.assertEqual([x["text"] for x in a], [x["text"] for x in b])


if __name__ == "__main__":
    unittest.main()
