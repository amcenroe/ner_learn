"""Uji normalisasi angka STT -> digit.

Jalankan dari root repo:  python -m unittest discover -s tests -t .
"""

import unittest

from src.normalize import (
    normalize_numbers,
    normalize_text,
    strip_fillers,
    words_to_digitstring,
    words_to_int,
)


class TestIntegerParsing(unittest.TestCase):
    def test_units(self):
        self.assertEqual(words_to_int(["lima"]), 5)
        self.assertEqual(words_to_int(["nol"]), 0)

    def test_teens(self):
        self.assertEqual(words_to_int(["sebelas"]), 11)
        self.assertEqual(words_to_int(["sembilan", "belas"]), 19)

    def test_tens_and_hundreds(self):
        self.assertEqual(words_to_int(["dua", "puluh"]), 20)
        self.assertEqual(words_to_int(["seratus"]), 100)

    def test_regression_tens_after_hundreds(self):
        # Bug klasik: "dua ratus lima puluh" harus 250, bukan 2050.
        self.assertEqual(
            words_to_int(["dua", "ratus", "lima", "puluh"]), 250
        )
        self.assertEqual(
            words_to_int(["seratus", "dua", "puluh", "lima", "ribu"]), 125_000
        )

    def test_scales(self):
        self.assertEqual(
            words_to_int(["dua", "juta", "lima", "ratus", "ribu"]), 2_500_000
        )
        self.assertEqual(
            words_to_int(["satu", "miliar", "dua", "juta"]), 1_002_000_000
        )
        self.assertEqual(
            words_to_int(["seribu", "sembilan", "ratus", "enam", "puluh", "satu"]),
            1961,
        )

    def test_digitstring(self):
        self.assertEqual(
            words_to_digitstring(["nol", "delapan", "satu", "dua"]), "0812"
        )
        self.assertIsNone(words_to_digitstring(["nol", "puluh"]))


class TestNormalizeNumbers(unittest.TestCase):
    def test_phone_spelled_digit_by_digit(self):
        self.assertEqual(
            normalize_numbers("nomornya nol delapan satu dua tiga empat lima"),
            "nomornya 0812345",
        )

    def test_nik_spelled(self):
        self.assertEqual(
            normalize_numbers(
                "NIK tiga dua nol empat nol satu dua lima nol sembilan "
                "sembilan nol nol nol nol satu"
            ),
            "NIK 3204012509900001",
        )

    def test_leading_zero_short_run(self):
        # "nol delapan" = 08, bukan 8.
        self.assertEqual(normalize_numbers("nomornya nol delapan"), "nomornya 08")

    def test_amount(self):
        self.assertEqual(
            normalize_numbers("rekening dua ratus lima puluh ribu"),
            "rekening 250000",
        )

    def test_date(self):
        self.assertEqual(
            normalize_numbers(
                "lahir dua puluh satu juni seribu sembilan ratus enam puluh satu"
            ),
            "lahir 21 juni 1961",
        )

    def test_punctuation_breaks_run(self):
        self.assertEqual(
            normalize_numbers("nol delapan satu dua, tiga empat lima"),
            "0812, 345",
        )

    def test_existing_digits_untouched(self):
        self.assertEqual(normalize_numbers("NIK 3204012509900001"), "NIK 3204012509900001")

    def test_non_number_text_untouched(self):
        self.assertEqual(normalize_numbers("saya tidak tahu"), "saya tidak tahu")

    def test_empty(self):
        self.assertEqual(normalize_numbers(""), "")

    def test_does_not_raise_on_garbage(self):
        self.assertIsInstance(normalize_numbers("nol nol nol ribu juta puluh"), str)


class TestFillers(unittest.TestCase):
    def test_removes_fillers(self):
        self.assertEqual(strip_fillers("eee nama saya Budi hmm"), "nama saya Budi")

    def test_keeps_real_names(self):
        self.assertEqual(strip_fillers("Eka dan Aan"), "Eka dan Aan")

    def test_normalize_text_calls_both(self):
        self.assertEqual(
            normalize_text("eee nomor saya nol delapan satu dua hmm"),
            "nomor saya 0812",
        )


if __name__ == "__main__":
    unittest.main()
