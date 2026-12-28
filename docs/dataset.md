# Dataset

---

## 1. Sumber

Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) berisi 5.400 ulasan dari 29 kategori produk di Tokopedia (Sutoyo et al., 2022). Setiap ulasan diberi satu label emosi secara manual, dengan kriteria yang disusun ahli psikologi berdasarkan Shaver's emotions model.

| Emosi | Ciri ulasan |
|---|---|
| Anger | Kata kasar, kemarahan, atau keluhan keras |
| Fear | Peringatan, kekhawatiran, keraguan, atau curiga |
| Happy | Pujian dan kepuasan |
| Love | Rasa suka yang kuat dan pujian berlebihan |
| Sad | Kekecewaan, penyesalan, atau merasa dirugikan |

---

## 2. Exploratory Data Analysis

Penelitian ini memakai kolom `Customer Review` dan `Emotion` dari `PRDECT-ID Dataset.csv`.

| Emosi | Data asli | Setelah duplikat dihapus |
|---|---|---|
| Happy | 1.770 | 1.753 |
| Sad | 1.202 | 1.185 |
| Fear | 920 | 892 |
| Love | 809 | 800 |
| Anger | 699 | 675 |
| **Total** | **5.400** | **5.305** |

Happy mencakup 33,0% data, sekitar 2,6 kali lebih banyak daripada anger (12,7%). Karena tidak seimbang, data latih perlu diaugmentasi.

Kata yang menonjol pada setiap emosi:

| Emosi | Kata |
|---|---|
| Happy | bagus, cepat, sesuai, mantap, terima kasih |
| Love | banget, recommended, seller, langganan |
| Anger | kecewa, lama, rusak, jelek, parah |
| Sad | kecewa, sedih, sayang, rugi, tidak sesuai |
| Fear | ragu, pecah, retur, batal |

---

## 3. Pembersihan Teks

Langkah di `Full_Fine_Tuning_Model_BERT.ipynb`:

1. Hapus ulasan yang sama persis.
2. Ubah menjadi huruf kecil.
3. Hapus tanda baca dan simbol.
4. Rapikan spasi berlebih.

Hasilnya disimpan di kolom `text_clean`.

---

## 4. Pembagian Dataset

Data dibagi menjadi 80% training set, 10% validation set, dan 10% test set dengan stratified split.

| Emosi | Training set | Validation set | Test set |
|---|---|---|---|
| Happy | 1.402 | 175 | 45 |
| Love | 640 | 80 | 45 |
| Anger | 540 | 68 | 45 |
| Sad | 948 | 118 | 45 |
| Fear | 714 | 89 | 45 |
| **Total** | **4.244** | **530** | **225** |

**Test set subsampling:** 45 ulasan diambil secara acak untuk setiap emosi, karena Gemini 2.5 Flash dibatasi 250 request per hari. Hasilnya adalah `test_llm.csv`, yang dipakai untuk menguji semua model.

---

## 5. Data Augmentation

Augmentasi menyamakan jumlah setiap emosi di training set.

| Emosi | Sebelum | Setelah |
|---|---|---|
| Happy | 1.402 | 1.402 |
| Love | 640 | 1.402 |
| Anger | 540 | 1.402 |
| Sad | 948 | 1.402 |
| Fear | 714 | 1.402 |

| Teknik | Cara | Contoh sebelum | Contoh setelah |
|---|---|---|---|
| Back translation | Diterjemahkan ke bahasa Inggris lalu kembali ke bahasa Indonesia dengan Googletrans | barang rusak ga guna sama sekali parah | Barang tersebut rusak dan sama sekali tidak berguna. |
| Synonym replacement | Kata diganti sinonimnya dari Tesaurus Bahasa Indonesia Pusat Bahasa | bahannya kelihatan murah | Bahannya tampak murah |

Di kode, synonym replacement dipakai kalau hasil back translation belum cukup.

---

## 6. File Data di Repository

| File | Baris | Isi |
|---|---|---|
| `PRDECT-ID Dataset.csv` | 5.400 | Dataset asli |
| `test_llm.csv` | 225 | Data uji untuk semua model |
| `dataset_augmented.csv` | 8.765 | Versi lama: seluruh data diseimbangkan **sebelum** dibagi |
| `train.csv`, `validation.csv` | 7.012 dan 876 | Hasil pembagian dari versi lama |
| `train.jsonl`, `validation.jsonl` | | Format percakapan untuk percobaan di luar cakupan skripsi |

File hasil alur di bagian 4 dan 5 (`df_balanced (3).csv`, `val (3).csv`, dan `test (3).csv`) disimpan di Google Drive dan tidak ada di repository.

> **Jangan memakai `train.csv` untuk melatih ulang model yang akan diuji dengan `test_llm.csv`.** File itu memuat 191 dari 225 ulasan uji.
