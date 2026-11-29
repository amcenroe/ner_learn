# Playbook: NER PII untuk Transkrip STT Bahasa Indonesia

Dokumen ini merangkum **apa yang benar-benar terjadi** saat membangun pipeline
ini—termasuk semua jebakan yang sudah kita kena. Anggap ini catatan lapangan,
bukan tutorial. Setiap angka di sini diukur, bukan dikira-kira.

---

## 0. Ringkasan satu halaman

**Masalah.** Transkrip STT Bahasa Indonesia berisi PII: NIK, nomor HP, email,
rekening, alamat, nama. Semua huruf kecil, tanpa tanda baca, angka sering dieja.

**Kesimpulan utama: ini bukan masalah "pilih model NER yang bagus".**
Ini masalah rekayasa data. Tiga lapis, dan lapis model justru yang paling kecil
perannya:

```
audio → ASR → [1] normalisasi → [2] regex → [3] model NER → masking
                  angka dieja     PII          PER/ADDR/
                  jadi digit       terstruktur  LOC/DOB
```

**Angka yang mengejutkan:** regex saja sudah menangkap **100% NIK, HP, email,
rekening, NPWP** dengan **precision 1.00**. Model NER tidak perlu membuktikan
bisa menangkap itu—tugasnya menutup 59% sisa, yaitu nama, alamat, kota, tanggal.

Kalau Anda hanya punya waktu sehari, kerjakan lapis 1 dan 2. Itu yang mencegah
kebocoran paling berbahaya.

---

## 1. Temuan terukur (pakai ini sebagai patokan)

### 1.1 Dataset NERGrit

| Split | Kalimat | Token | Token berkapital |
|---|---|---|---|
| train | 12.532 | 309.188 | 74.681 (24,2%) |
| validation | 2.521 | 61.680 | 13.697 (22,2%) |
| test | 2.399 | 64.569 | 14.111 (21,9%) |

19 tipe entitas. Yang relevan untuk PII: `PER`, `GPE`, `LOC`, `DAT`, `TIM`.
**Yang tidak ada sama sekali:** ADDR, NIK, PHONE, EMAIL, BANKACC, NPWP.
Kekosongan itu harus diisi data sintetis atau anotasi sendiri.

### 1.2 Kapital adalah jalan pintas model (ini yang paling penting)

| Tipe `B-` | Berawalan kapital |
|---|---|
| **PER** | **99,6%** |
| GPE | 98,9% |
| ORG | 89,3% |
| LOC | 86,7% |
| DAT | 60,8% |
| *semua token (baseline)* | *24,0%* |

Baca angkanya begini: 99,6% nama orang diawali huruf besar, sementara token biasa
hanya 24%. Model tidak perlu belajar konteks untuk menemukan PER—cukup belajar
tipografi. Begitu masuk transkrip STT lowercase, seluruh keunggulan itu lenyap.

**Akibatnya:** model berkapital yang mencetak F1 0,90 di NERGrit tidak menjanjikan
apa pun untuk transkrip Anda. Latih dengan distribusi yang sama dengan deployment.

### 1.3 Baseline regex (tanpa model apa pun)

Diukur pada 300 kalimat sintetis, entity-level strict:

| Tipe | Recall | Precision |
|---|---|---|
| NIK / PHONE / EMAIL / BANKACC / NPWP | **1,00** | 1,00 |
| ADDR (hanya kode pos) | 0,27 | 1,00 |
| PER / LOC / DOB / PLATE | 0,00 | – |
| **Total** | **0,41** | **1,00** |

Leakage 59%, **nol false positive**. Ini garis start Anda. Kalau model tidak
menurunkan leakage di bawah 59% pada data asli, model itu belum berguna.

### 1.4 Model siap pakai (pembanding)

`0xcynyx/ner-pii-indonesian-mini` — 11,1M parameter, 11,7 MB INT8 ONNX,
12,1 ms/dokumen di CPU. Tipe: PER, LOC, DATE_TIME, EMAIL, PHONE, GENDER, SSN(NIK).

**Baca angka F1-nya dengan hati-hati.** F1 0,9049 itu *agreement dengan teacher*
(model guru XLM-R large) pada distribusi yang mirip, dengan data latih mayoritas
sintetis template dan **satu epoch**. Itu bukan benchmark independen, dan
distribusi STT sangat berbeda. Pakai sebagai titik awal, bukan patokan.

---

## 2. Jebakan yang sudah kita kena (hemat waktu Anda)

### 2.1 NERGrit tidak bisa dimuat dengan `load_dataset()`

```
RuntimeError: Dataset scripts are no longer supported, but found id_nergrit_corpus.py
```

Repo HF `grit-id/id_nergrit_corpus` **tidak berisi data**, hanya berisi script
pengunduh. `datasets>=4.0` menolak script.

Dua jalan keluar:
- `pip install "datasets<4.0"` — cepat, tapi mengunci versi lama
- **dipakai di repo ini:** ambil arsip GitHub langsung, parse CoNLL sendiri
  (`src/nergrit.py`). Lebih tahan lama, dan Anda bisa membaca file mentahnya.

URL arsip (dari `_URLs` di script aslinya):
`https://github.com/cahya-wirawan/indonesian-language-models/raw/master/data/nergrit-corpus_20190726_corrected.tgz`

Format di dalamnya: `token<TAB>tag` per baris, kalimat dipisah baris kosong.
Satu baris yang tidak tepat dua kolom = batas kalimat.

### 2.2 `TrainingArguments` berubah antar versi maya

| Gejala | Sebab | Solusi |
|---|---|---|
| `TypeError: unexpected keyword 'warmup_ratio'` | transformers **v5** menghapusnya | terjemahkan ke `warmup_steps` |
| `evaluation_strategy` tidak dikenal | 4.46 mengganti nama | pakai `eval_strategy` |
| `tokenizer=` ditolak `Trainer` | v5 → `processing_class` | deteksi lewat `inspect.signature` |

Pola yang dipakai repo ini: **periksa signature, jangan asumsikan versi.**
`src/compat.py`. Ini lebih baik daripada menulis kode untuk satu versi tertentu.

### 2.3 `tokenizer.batch_decode` gagal pada kolom yang belum di-pad

```
TypeError: 'list' object cannot be interpreted as an integer
while processing 'ids'
```

Terjadi saat men-decode hasil `.map()` (panjang `input_ids` tidak seragam).
**Solusi: jangan decode.** Kalau hanya perlu memeriksa isi token, pakai
`convert_ids_to_tokens`. Lebih murah dan tidak rapuh.

### 2.4 Bug yang hampir tidak terlihat

| Bug | Gejala | Perbaikan |
|---|---|---|
| Parser bilangan | "dua ratus lima puluh ribu" → **2.050.000** | `puluh`/`ratus` hanya mengalikan akumulator lokal, bukan total |
| Email di akhir kalimat | `budi@gmail.com.` tidak cocok sama sekali | TLD harus `[A-Za-z]{2,}`, titik tidak boleh ditelan |
| NPWP 16 digit | bertabrakan dengan NIK | format bertitik bebas; format polos **wajib cue "npwp"** |
| BIO terputus | `B-EMAIL`, `O` (@), `I-EMAIL` | jangan buang tanda baca di tengah span, hanya di tepi |
| Offset bergeser | gold dianotasi di teks mentah, prediksi di teks ternormalisasi | **normalisasi dulu, baru anotasi** |
| Filler removal | "eee" dibuang → semua offset setelahnya bergeser | sama seperti di atas |

Yang terakhir itu paling berbahaya karena **tidak ada error**—hanya recall yang
tiba-tiba terlihat buruk. `src/evaluate.py` punya `check_alignment()` yang
memperingatkan.

### 2.5 Bug paling mahal: tokenizer rusak TANPA error

Gejalanya: training berjalan normal, tidak ada exception, tapi `eval_loss` macet
di ~0,65 dan F1 = 0,0036 setelah 5 epoch penuh.

Penyebabnya:

```
AutoTokenizer -> AlbertTokenizer, vocab_size = 5
isi vocab: [PAD], [UNK], [SEP], [CLS], [MASK]
```

`indobenchmark/indobert-lite-base-p1` mengaku `AlbertTokenizer` (SentencePiece),
padahal berkasnya `vocab.txt` bergaya WordPiece (29.999 baris, ada `##`). Di
transformers v5, `vocab.txt` bahkan tidak ikut terunduh, sehingga tokenizer
"berhasil" dimuat dengan kosakata 5 token. **Seluruh kata menjadi `[UNK]`** —
model hanya melihat deretan angka identik.

Deteksi dalam 5 detik:

```python
tok = AutoTokenizer.from_pretrained(MODEL)
print(tok.vocab_size)                              # < 1000? rusak
print(tok.convert_ids_to_tokens(tok("budi")["input_ids"]))
# ['[CLS]', '[UNK]', '[SEP]']  -> rusak
```

Perbaikan: pakai `BertTokenizerFast` untuk model ini (`src/tokenizer_utils.py`
melakukannya otomatis sebagai fallback).

**Pelajaran paling penting:** pemeriksaan "semua token lowercase" yang saya
bangun sebelumnya **lulus palsu**, karena `[UNK]` tidak mengandung huruf besar.
Validasi yang tidak mengukur kualitas tokenizer bisa memberi rasa aman yang salah.
Karena itu `check_case` sekarang juga melaporkan `unk_ratio`, dan `train.py`
berhenti sendiri bila `unk_ratio > 20%`.

### 2.6 Bug label: hasil model dibuang diam-diam

`pipeline.py` punya peta alias label untuk model pihak ketiga
(`PER/LOC/DATE_TIME/SSN`). Model hasil fine-tune kita memakai skema sendiri
(`PER/ADDR/LOC/DOB/...`), sehingga label `ADDR` dan `DOB` **tidak ada di peta**
dan dibuang sebelum masking. Akibatnya recall ADDR/DOB = 0 padahal model sudah
memprediksinya.

Terukur: setelah diperbaiki, leakage 18,2% -> 0% pada data uji sintetis.

Aturannya: terima label apa adanya kalau sudah ada di `ENTITY_TYPES`; peta alias
hanya untuk label asing.

### 2.7 Konflik span: regex membunuh span model yang lebih panjang

Kode pos ditangkap regex sebagai `ADDR` (prioritas 2), sementara model
memprediksi alamat utuh sebagai `ADDR` (prioritas 1). Aturan "regex menang"
membuang span model yang lebih panjang -> recall alamat jatuh ke level kode pos
saja (terukur 0,27).

Perbaikan: span regex yang **terkandung sepenuhnya** di dalam span model
berlabel sama dibuang. Sisa recall ADDR: 1,00.

### 2.8 Jebakan harness pengukuran (terkena dua kali)

Mengukur pada teks asli tapi memprediksi pada teks ternormalisasi membuat semua
offset bergeser begitu ada filler ("eee") yang dibuang. Gejalanya: semua tipe
tiba-tiba recall-nya rendah, termasuk yang seharusnya sempurna.

Aturan: **normalisasi dulu, baru anotasi.** Atau, saat mengukur, saring baris
yang teksnya berubah oleh normalisasi:

```python
rows = [r for r in rows if normalize_text(r["text"]) == r["text"]]
```

### 2.9 Soal GPU

| | V100 SXM2 16GB | RTX 4090 24GB |
|---|---|---|
| Arsitektur | Volta sm_70 (**EOL**) | Ada sm_89 |
| bf16 | ❌ | ✅ |
| CUDA 13 / PyTorch baru | ❌ gagal `no kernel image` | ✅ |

Untuk model 11M dan 16,5k kalimat, keduanya **berlebihan**. VRAM terpakai < 1 GB.
Latihan selesai dalam hitungan menit. Ambil 1 GPU, jangan 8.

Yang benar-benar butuh GPU besar adalah **batch transkripsi Whisper large-v3**
(~10 GB). Di situ 4090 menang 2–3x.

---

## 3. Prosedur menjalankan

### 3.1 Sekali saja: siapkan data

```bash
python -m src.nergrit          # unduh 15 MB, cetak statistik
```

Harus keluar: `12532 / 2521 / 2399` kalimat. Kalau tidak persis, parsingnya salah.

### 3.2 Sebelum training: verifikasi

```bash
python -m src.check_case                    # laporan
python -m src.check_case --require-lowercase # gerbang: exit 1 kalau masih cased
```

Yang diharapkan:

```
== Tahap 1 == train 309188 token, 74681 berkapital   ← ds utuh, normal
== Tahap 2 == train 0 token berkapital               ← transform benar
== Tahap 3 == OK: seluruh token lowercase            ← yang diterima model
```

Tahap 3 yang menentukan. Tahap 2 hanya membuktikan fungsi bantuannya bekerja.

### 3.3 Training

```bash
python -m src.train --epochs 5 --synthetic 4000 --save-steps 500 --lowercase --bf16
```

Tiga baris yang wajib dicek di awal:

```
[data] train: 16532 kalimat (4000 sintetis ditambahkan)
[precision] bf16
[case] lowercase=ON          ← kalau OFF, hentikan
```

`pooler UNEXPECTED` dan `classifier MISSING` saat load model itu **normal**—
pooler dibuang, kepala klasifikasi baru diinisialisasi.

### 3.4 Membaca hasil

`models/pii-ner/eval.json`:

| Kunci | Bermakna? |
|---|---|
| `eval_f1_PER`, `eval_f1_LOC`, `eval_f1_DOB` | ✅ ya |
| `eval_f1_NIK`, `eval_f1_PHONE`, `eval_f1_EMAIL` | ❌ **selalu 0** |

Angka 0 itu artefak: validasi memakai NERGrit yang tidak punya tipe tersebut.
**Jangan naikkan epoch untuk mengejarnya.**

### 3.5 Evaluasi yang benar

```bash
python -m src.evaluate --gold data/eval.jsonl --pred data/pred.jsonl
```

Format: `{"text": "...", "spans": [{"start":0,"end":4,"label":"PER"}]}`

Yang dipantau, berurutan:

1. **`leakage_rate` per tipe** — target 0 untuk NIK/PHONE/EMAIL
2. **entity-level recall per tipe** (strict: batas dan label harus sama persis)
3. **over-masking** — kalau 40% transkrip jadi `<PER>`, teksnya tak berguna
4. performa pada **transkrip STT asli**, bukan NERGrit test

**Jangan pakai token-level F1.** Satu digit NIK yang lolos hanya terlihat sebagai
1/16 kesalahan token, padahal itu kebocoran penuh.

---

## 4. Yang belum selesai (urutan prioritas)

1. **Anotasi 300–500 transkrip STT asli.** Ini hambatan sesungguhnya, bukan GPU
   dan bukan model. Tanpa ini, semua angka hanya proksi.
2. **Lapis cue + gazetteer untuk PER.** Karena kapital hilang, frasa
   "nama saya X", "Bapak/Ibu X", "saya X" menjadi sinyal terkuat—dan itu
   regex-able. Tambah daftar 5.000–20.000 nama Indonesia.
3. **Bandingkan cased vs lowercase** pada transkrip yang sama. Selisihnya adalah
   harga empiris hilangnya kapital, pada data Anda.
4. **Truecasing atau ganti ASR.** Kalau ASR masih bisa dipilih, Whisper large-v3
   mengeluarkan huruf besar dan tanda baca untuk Bahasa Indonesia—itu
   memperbaiki masalah di hulu, bukan menambal di hilir.

---

## 5. Aturan yang saya sarankan Anda pegang

- **Recall di atas precision.** Untuk PII, lebih baik over-mask daripada bocor.
  Tapi pantau over-masking agar transkrip tetap berguna.
- **Regex dulu, model kemudian.** Untuk format eksak, model tidak akan menang.
- **Satu sumber kebenaran data.** Simpan dataset asli utuh (cased); terapkan
  lowercase di dalam fungsi tokenisasi. Jangan duplikasi file.
- **Ukur sebelum percaya.** Setiap angka di dokumen ini datang dari pengukuran,
  termasuk yang mengejutkan (99,6%).
- **Versi library adalah sumber bug.** Periksa signature, jangan asumsikan.

---

## 5b. Lingkungan yang terbukti bekerja

Kombinasi ini yang akhirnya jalan di RTX 4090 (driver 580, CUDA 13.2):

| Paket | Versi | Catatan |
|---|---|---|
| transformers | **4.57.6** | v5 merusak tokenizer ALBERT (`vocab_size=5`) dan menghapus `warmup_ratio` |
| datasets | **3.6.0** | v5 menuntut `huggingface_hub` v2 yang bentrok dengan transformers 4.x |
| huggingface_hub | 0.36.2 | |
| evaluate | 0.4.6 | |
| sentencepiece + protobuf | — | **wajib** untuk tokenizer ALBERT di v4 |

Catatan operasional:

- venv dibuat oleh `uv` sehingga **tidak punya `pip` maupun `ensurepip`**. Pasang
  ulang `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`) lalu
  `uv pip install --python .venv/bin/python ...`.
- `Dataset.from_dict` dengan tag **string** perlu `Features` eksplisit; tanpa itu
  pyarrow mencoba `int64` dan gagal (`ArrowInvalid`).
- `Dataset.map` pada datasets 3.6 bisa gagal menulis kolom tag string. Untuk
  diagnostik, panggil `tokenizer(...)` langsung—tidak perlu `map`.

### Hasil terukur (held-out sintetis, 306 kalimat, offset terverifikasi)

| | Precision | Recall | F1 | Leakage |
|---|---|---|---|---|
| Regex saja | 1,000 | 0,435 | 0,606 | **56,5%** |
| Regex + model | 1,000 | 1,000 | 1,000 | **0,0%** |

**Baca dengan skeptis.** Angka 0% itu data sintetis dari template yang sama
dengan data latih (hanya beda seed)—itu hafalan template, bukan generalisasi.
Angka generalisasi yang jujur adalah validasi NERGrit (teks berita, tak terlihat
saat training): **overall F1 0,9146; PER 0,9308; LOC 0,8807; DOB 0,9503**.

Untuk transkrip STT asli, **belum ada angka sama sekali**—dan itu pekerjaan
berikutnya.

## 6. Perintah lengkap (ringkas)

```bash
# data
python -m src.nergrit
python -m src.synth --n 4000

# verifikasi
python -m src.check_case --require-lowercase
python -m unittest discover -s tests -t .

# latih
python -m src.train --epochs 5 --synthetic 4000 --save-steps 500 --lowercase --bf16

# evaluasi
python -m src.evaluate --gold data/eval.jsonl --pred data/pred.jsonl

# pakai
python -m src.pipeline < transkrip.txt
```
