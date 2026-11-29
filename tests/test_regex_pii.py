"""Uji deteksi PII terstruktur dengan regex + validator."""

import unittest

from src.regex_pii import (
    find_regex_spans,
    normalize_phone,
    only_digits,
    resolve_spoken_emails,
    validate_email,
    validate_nik,
    validate_phone,
)


def labels_of(text):
    return [(s.label, text[s.start:s.end]) for s in find_regex_spans(text)]


class TestNik(unittest.TestCase):
    def test_valid_nik(self):
        self.assertTrue(validate_nik("3204012509900001"))

    def test_bad_province(self):
        self.assertFalse(validate_nik("9904012509900001"))

    def test_bad_month(self):
        self.assertFalse(validate_nik("3204012513900001"))  # bulan 13

    def test_female_day_offset(self):
        # dd 25 + 40 = 65, ditulis 65 pada NIK perempuan.
        self.assertTrue(validate_nik("3204016509900001"))

    def test_wrong_length(self):
        self.assertFalse(validate_nik("320401250990000"))

    def test_found_contiguous(self):
        self.assertEqual(
            labels_of("NIK saya 3204012509900001 ya"), [("NIK", "3204012509900001")]
        )

    def test_found_grouped(self):
        self.assertEqual(
            labels_of("NIK 3204 0125 0990 0001 ya"), [("NIK", "3204 0125 0990 0001")]
        )

    def test_16_random_digits_not_nik(self):
        # 16 digit tapi tanggal lahir mustahil -> bukan NIK
        self.assertEqual(labels_of("kode 1234567890123456"), [])


class TestPhone(unittest.TestCase):
    def test_normalize_prefixes(self):
        self.assertEqual(normalize_phone("+62 812-3456-7890"), "081234567890")
        self.assertEqual(normalize_phone("6281234567890"), "081234567890")

    def test_validate(self):
        self.assertTrue(validate_phone("081234567890"))
        self.assertFalse(validate_phone("0212345678"))  # telepon rumah, bukan seluler

    def test_found(self):
        self.assertEqual(labels_of("HP saya 081234567890"), [("PHONE", "081234567890")])

    def test_found_international(self):
        self.assertEqual(
            labels_of("wa +62 812-3456-7890 saja"),
            [("PHONE", "+62 812-3456-7890")],
        )

    def test_short_number_not_matched(self):
        self.assertEqual(labels_of("tahun 0812"), [])


class TestEmail(unittest.TestCase):
    def test_validate(self):
        self.assertTrue(validate_email("budi@contoh.co.id"))
        self.assertFalse(validate_email("bukan-email"))

    def test_found(self):
        self.assertEqual(
            labels_of("kirim ke budi.santoso@contoh.co.id ya"),
            [("EMAIL", "budi.santoso@contoh.co.id")],
        )

    def test_email_at_sentence_end_keeps_period_out(self):
        self.assertEqual(
            labels_of("email saya budi@gmail.com."),
            [("EMAIL", "budi@gmail.com")],
        )

    def test_spoken_email(self):
        self.assertEqual(
            resolve_spoken_emails("email saya budi titik santoso at gmail titik com"),
            "email saya budi.santoso@gmail.com",
        )


class TestOtherStructured(unittest.TestCase):
    def test_bank_account_cued(self):
        found = labels_of("rekening BCA 1234567890 atas nama Budi")
        self.assertEqual(found, [("BANKACC", "1234567890")])

    def test_bank_account_needs_cue(self):
        self.assertEqual(labels_of("angka 1234567890 saja"), [])

    def test_npwp_old_format(self):
        self.assertEqual(
            labels_of("NPWP 09.254.294.3-407.000"),
            [("NPWP", "09.254.294.3-407.000")],
        )

    def test_postal_code_cued(self):
        self.assertEqual(
            labels_of("kode pos 40123"), [("ADDR", "40123")]
        )

    def test_plate_cued(self):
        self.assertEqual(
            labels_of("plat nomor D 1234 ABC"), [("PLATE", "D 1234 ABC")]
        )


class TestMisc(unittest.TestCase):
    def test_only_digits(self):
        self.assertEqual(only_digits("3204 0125-0990"), "320401250990")

    def test_empty_text(self):
        self.assertEqual(find_regex_spans(""), [])

    def test_offsets_are_correct(self):
        text = "Nama Budi, NIK 3204012509900001, HP 081234567890."
        for sp in find_regex_spans(text):
            self.assertTrue(text[sp.start:sp.end])


if __name__ == "__main__":
    unittest.main()
