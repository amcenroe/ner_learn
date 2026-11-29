# ner_learn — Deteksi & Penyamaran PII Bahasa Indonesia untuk Transkrip STT

Repo belajar NER untuk kasus nyata: menyamarkan PII dari hasil *speech-to-text*
berbahasa Indonesia (NIK, nomor HP, email, rekening, alamat, nama, tanggal lahir).

Proyek ini sengaja **tidak** bertumpu pada satu model. Alasannya ada di bawah.

---

> **Dokumentasi lapangan:** semua temuan terukur, jebakan versi library, dan
> prosedur menjalankan ada di **[docs/PLAYBOOK.md](docs/PLAYBOOK.md)** — baca itu
> sebelum mulai.

## 1. Kenapa bukan "satu model saja"

Teks STT punya sifat yang merusak model NER yang dilatih di teks Wikipedia:

| Sifat STT | Akibat |
|---|---|
| Angka dieja: "nol delapan satu dua" | regex tidak pernah cocok |
| Tanpa tanda baca & kapital (sebagian ASR) | model cased kehilangan sinyal |
| Kata terpotong, filler ("eee", "anu") | batas entitas bergeser |
| Nama Indonesia sering 1 kata & mirip kata umum | precision jatuh |

Karena itu pipeline disusun tiga lapis:

```
audio → ASR → [1] normalisasi angka → [2] regex PII → [3] model NER → masking
                                                          ↑
                                         hanya untuk PER / ADDR / LOC / DOB
```

**Regex bukan pelengkap, tapi tulang punggung.** Untuk NIK, HP, email, rekening,
NPWP, formatnya eksak — regex lebih akurat daripada model mana pun dan sekaligus
memperbaiki batas span yang dipotong model. Model dipakai untuk tipe yang memang
tidak punya format: nama, alamat, kota, tanggal.

---

## 2. Instalasi

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch diinstal terpisah karena pilihannya bergantung GPU:

```bash
# RTX 4090 / A100 / L4 (Ada ke atas): bebas, pakai wheel terbaru
pip install torch --index-url https://download.pytorch.org/whl/cu126

# V100 / Tesla T4 (Volta/Turing): JANGAN pakai cu13x — sm_70 sudah dibuang.
pip install "torch>=2.5,<2.8" --index-url https://download.pytorch.org/whl/cu126
```

Verifikasi cepat sebelum mulai (terutama di V100):

```python
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
torch.ones(1).cuda()   # kalau ini error: wheel tidak punya kernel untuk GPU Anda
```

---

## 3. Mulai tanpa GPU dan tanpa training

```bash
python -m unittest discover -s tests -t .    # 117 test, murni stdlib
python -m src.synth --n 4000                 # data sintetis
```

Coba pipeline pada transkrip yang angka-nya dieja:

```python
from src.pipeline import mask_transcript

t = ("eee nama saya Budi Santoso NIK saya tiga dua nol empat nol satu dua lima "
     "nol sembilan sembilan nol nol nol nol satu nomor hp nol delapan satu dua "
     "satu tiga empat lima enam tujuh delapan")

r = mask_transcript(t)          # ner=None -> hanya regex
print(r.text)
# nama saya Budi Santoso NIK saya <NIK> nomor hp <PHONE>
print(r.mapping["<NIK>"])       # 3204012509900001
```

Perhatikan: `Budi Santoso` **tidak** tersamar. Itu celah yang harus ditutup
model — dan sekarang Anda punya angka baseline untuk dibandingkan.

---

## 4. Training

```bash
python -m src.train --epochs 5 --synthetic 4000 --save-steps 500
python -m src.train --resume          # lanjut kalau instance mati
```

Default `indobenchmark/indobert-lite-base-p1` (~11M parameter, vocab Indonesia).
Model ini selesai 1 epoch dalam hitungan detik di GPU apa pun; bahkan CPU mampu.

Hal yang mudah salah di sini, dan sudah ditangani:

- **Sub-token lanjutan diberi `-100`.** WordPiece memecah "Santoso" jadi
  `Santo` + `##so`. Kalau keduanya diberi label, F1 turun tanpa sebab jelas.
- **`fp32` sebagai default.** bf16 hanya aktif kalau `--bf16` dan GPU mendukung.
  V100 tidak punya bf16.
- **`eval_strategy` vs `evaluation_strategy`** dideteksi otomatis (berubah di
  transformers 4.46).
- **`processing_class` vs `tokenizer`** pada `Trainer` juga dideteksi otomatis.

### Soal mesin cloud

Untuk beban kerja ini, GPU apa pun di atas T4 sudah berlebihan: model 11M dengan
batch 64 × seq 256 memakai VRAM < 1 GB.

- Ambil **1 GPU**, jangan 8. Multi-GPU untuk model sekecil ini hanya menambah bug.
- **RTX 4090 lebih baik daripada V100** bukan karena lebih cepat, tapi karena
  bebas urusan sm_70 / CUDA 13 / bf16.
- Set `save_steps` agar checkpoint sering tersimpan — instance marketplace bisa
  hilang sewaktu-waktu ("Few available").
- Kalau provider memberi **Shared Public IP**: jangan pernah buka Jupyter tanpa
  token. Pakai SSH tunnel (`ssh -L 8888:localhost:8888`) dan jangan bind ke
  `0.0.0.0`.
- **Data asli ≠ data latihan.** Untuk belajar, pakai NERGrit + data sintetis.
  Mengirim transkrip asli berisi NIK ke GPU di yurisdiksi lain adalah masalah
  kepatuhan, bukan masalah teknis — dan justru itu yang sedang Anda cegah.

---

## 5. Dataset — dan lubangnya

`grit-id/id_nergrit_corpus` (config `ner`): 12.532 train / 2.521 validasi /
2.399 test, 19 tipe entitas.

| Punya NERGrit | Tidak punya (harus sintetis / anotasi sendiri) |
|---|---|
| PER, LOC, GPE, ORG, DAT, TIM, CRD, FAC, … | **ADDR, NIK, PHONE, EMAIL, BANKACC, NPWP** |

Pemetaan yang dipakai (`src/labels.py`): `PER→PER`, `GPE/LOC→LOC`,
`DAT/TIM→DOB`, sisanya `O`. Pemetaan `DAT→DOB` secara semantik kasar (DAT bisa
tanggal apa saja), tapi untuk masking itu tidak masalah: semua tanggal disamarkan.

Taksonomi sengaja kecil: **10 tipe**. Setiap tipe tambahan menurunkan recall, dan
untuk masking recall jauh lebih penting daripada precision.

---

## 6. Baseline yang sudah terukur

Sebelum menulis satu baris model pun, regex saja sudah begini (300 kalimat
sintetis, `src/evaluate.py`, entity-level strict):

| Tipe | Recall | Precision |
|---|---|---|
| NIK | 1.00 | 1.00 |
| PHONE | 1.00 | 1.00 |
| EMAIL | 1.00 | 1.00 |
| BANKACC | 1.00 | 1.00 |
| NPWP | 1.00 | 1.00 |
| ADDR (hanya kode pos) | 0.27 | 1.00 |
| PER | 0.00 | – |
| LOC | 0.00 | – |
| DOB | 0.00 | – |
| PLATE | 0.00 | – |
| **Total** | **0.41** | **1.00** |

Leakage 59%, dan **nol false positive**. Artinya: model NER tugasnya bukan
menangkap NIK (sudah 100% oleh regex), tapi menutup PER / LOC / DOB dan alamat
yang tidak berformat. Ini yang membuat Anda bisa mengukur apakah training
benar-benar berguna, bukan sekadar "F1 naik".

> **Penting:** anotasi gold harus dilakukan pada teks yang **sudah dinormalisasi**.
> Kalau gold dilabeli di transkrip mentah lalu prediksi jalan di teks
> ternormalisasi, offset bergeser dan semua span tampak meleset. `src/evaluate.py`
> memperingatkan hal ini lewat `check_alignment()`.

## 7. Soal huruf besar/kecil (STT lowercase)

Keluaran STT biasanya huruf kecil semua, sedangkan NERGrit adalah teks berita
berkapital. Ini bukan detail sepele—sudah diukur pada NERGrit train:

| Ukuran | NERGrit | STT lowercase |
|---|---|---|
| Token berawalan kapital | **24.9%** | 0% |
| `B-PER` yang berkapital | **99.6%** | – |
| `B-GPE` yang berkapital | 98.9% | – |
| `B-LOC` yang berkapital | 86.7% | – |

Artinya kapital hampir merupakan diskriminator sempurna untuk PER: 99.6% entitas
nama orang diawali huruf besar, sementara hanya 24% token biasa demikian. Kalau
model dilatih dengan kapital lalu memprediksi teks lowercase, sinyal terkuatnya
hilang begitu saja.

Solusinya: samakan distribusi, jangan menambal di hilir.

```bash
python -m src.train --epochs 5 --synthetic 4000 --save-steps 500 --lowercase
```

`--lowercase` menurunkan seluruh teks (train **dan** validasi) ke huruf kecil,
sehingga metrik yang keluar mencerminkan kondisi deployment, bukan kondisi ideal.

Yang perlu Anda antisipasi: F1 `PER` akan **turun** dibanding run berkapital. Itu
bukan kemunduran—itu angka yang jujur. Model berkapital yang mencetak F1 0.90 di
NERGrit tidak menjanjikan apa pun untuk transkrip Anda.

Cek mismatch pada data Anda sendiri sebelum training:

```python
from src.casing import compare
print(compare(teks_nergrit, teks_stt_anda, "NERGrit", "STT saya"))
```

## 8. Evaluasi

Token-level F1 menyesatkan di sini: satu digit NIK yang lolos hanya terlihat
sebagai 1/16 kesalahan token, padahal itu kebocoran penuh. Karena itu:

```bash
python -m src.evaluate --gold data/eval.jsonl --pred data/pred.jsonl
```

Menghasilkan **entity-level strict P/R/F1 per tipe** dan **leakage rate** — fraksi
span PII asli yang tidak tertutup prediksi sama sekali. Untuk NIK / PHONE /
EMAIL, target leakage harus **0** pada set uji yang Anda beri label manual.

Format JSONL: `{"text": "...", "spans": [{"start":0,"end":4,"label":"PER"}]}`

Yang perlu dilacak berbarengan:

- `leakage_rate` per tipe → menentukan kebocoran
- `over_masking` → kalau 40% transkrip jadi `<PER>`, teksnya tak berguna lagi
- performa pada **transkrip STT asli**, bukan hanya NERGrit test set

---

## 9. Tangga belajar

1. **Baseline regex** (`src/pipeline.py`, `ner=None`) — catat angka leakage-nya.
2. **Fine-tune IndoBERT-lite di NERGrit** — pelajari BIO, subword alignment,
   `seqeval`. Ini inti NER.
3. **Ganti label ke taksonomi PII** + data sintetis (`src/synth.py`) — NERGrit
   tidak punya tipe terstruktur, jadi di sini Anda belajar augmentasi data.
4. **Bandingkan dengan model siap pakai** (`0xcynyx/ner-pii-indonesian-mini`) dan
   zero-shot GLiNER — lihat mana yang menang di distribusi Anda.
5. **Evaluasi di transkrip asli** → error analysis per tipe → putuskan mana yang
   diserahkan ke regex vs model.

---

## 10. Struktur

```
src/
  normalize.py   angka dieja -> digit + buang filler
  regex_pii.py   NIK/HP/email/rekening/NPWP + validator (NIK dicek tgl lahirnya)
  spans.py       Span, resolusi tumpang tindih (regex menang atas model)
  mask.py        placeholder bertipe / bernomor / parsial + unmask
  synth.py       generator kalimat PII sintetis (menutup lubang NERGrit)
  pipeline.py    rangkaian ujung-ke-ujung + pembungkus model
  train.py       fine-tune + metrik seqeval
  evaluate.py    entity-level P/R/F1 + leakage rate
tests/           117 test, tanpa dependensi eksternal
```

## 11. Batasan

- Data sintetis berbasis template → model akan kuat pada teks seperti formulir
  dan **lemah pada prosa bebas**. Ini keterbatasan nyata, bukan detail.
- `validate_nik` hanya memeriksa kode provinsi dan tanggal lahir; NIK palsu
  dengan struktur benar tetap lolos.
- Pipeline ini bukan bukti kepatuhan. Validasi recall pada data Anda sendiri
  sebelum mengandalkannya.
