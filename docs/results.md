# Hasil dan Pembahasan

Ringkasan Bab III dan Bab IV skripsi. Semua model diuji dengan 225 ulasan yang sama.

---

## 1. Efektivitas dan Efisiensi Model Fine-Tuning

| Model | Precision | Recall | F1 score | Accuracy | Latency (detik/sampel) | Throughput (sampel/menit) |
|---|---|---|---|---|---|---|
| **IndoBERT** | **0,85** | **0,84** | **0,84** | **0,84** | 0,180 | 332,62 |
| DistilBERT | 0,78 | 0,77 | 0,77 | 0,77 | **0,093** | **647,61** |
| mBERT | 0,73 | 0,73 | 0,72 | 0,73 | 0,170 | 353,08 |
| RoBERTa | 0,71 | 0,70 | 0,70 | 0,70 | 0,163 | 367,55 |

Precision, recall, dan F1 score memakai macro average.

---

## 2. Efektivitas dan Efisiensi Model Generative AI

| Model | Shot | Precision | Recall | F1 score | Accuracy | Latency | Throughput |
|---|---|---|---|---|---|---|---|
| GPT-5.1 | 0 | 0,71 | 0,57 | 0,50 | 0,57 | 1,20 | 49,88 |
| | 5 | 0,63 | 0,63 | 0,60 | 0,63 | 1,13 | 53,31 |
| | 10 | 0,64 | 0,63 | 0,63 | 0,63 | 1,17 | 51,07 |
| | 15 | 0,63 | 0,63 | 0,62 | 0,63 | 1,12 | 53,76 |
| | 20 | 0,64 | 0,64 | 0,63 | 0,64 | 1,26 | 47,74 |
| | 25 | 0,65 | 0,64 | 0,64 | 0,64 | 1,40 | 42,87 |
| Gemini 2.5 Flash | 0 | 0,53 | 0,61 | 0,55 | 0,61 | 4,17 | 14,37 |
| | 5 | 0,62 | 0,62 | 0,58 | 0,62 | 4,59 | 13,07 |
| | 10 | 0,65 | 0,61 | 0,58 | 0,61 | 4,80 | 12,50 |
| | 15 | 0,68 | 0,64 | 0,60 | 0,64 | 4,87 | 12,32 |
| | 20 | 0,64 | 0,63 | 0,58 | 0,63 | 4,68 | 12,81 |
| | 25 | 0,68 | 0,64 | 0,60 | 0,64 | 4,98 | 12,06 |
| Gemma 3:12B | 0 | 0,50 | 0,56 | 0,50 | 0,56 | 6,82 | 8,79 |
| | 5 | 0,65 | 0,63 | 0,59 | 0,63 | 6,84 | 8,77 |
| | 10 | 0,61 | 0,57 | 0,52 | 0,57 | 22,77 | 2,64 |
| | 15 | 0,60 | 0,59 | 0,54 | 0,59 | 35,74 | 1,68 |
| | 20 | 0,58 | 0,58 | 0,54 | 0,58 | 41,86 | 1,43 |
| | 25 | 0,59 | 0,57 | 0,53 | 0,57 | 47,37 | 1,27 |
| Llama 3.1:8B | 0 | 0,51 | 0,52 | 0,39 | 0,52 | 4,98 | 12,06 |
| | 5 | 0,51 | 0,52 | 0,47 | 0,52 | 5,43 | 11,05 |
| | 10 | 0,54 | 0,55 | 0,50 | 0,55 | 5,67 | 10,57 |
| | 15 | 0,57 | 0,56 | 0,53 | 0,56 | 5,55 | 10,80 |
| | 20 | 0,56 | 0,57 | 0,55 | 0,57 | 5,86 | 10,24 |
| | 25 | 0,54 | 0,56 | 0,53 | 0,56 | 5,86 | 10,24 |

- **Efektivitas:** GPT-5.1 (25-shot) adalah Generative AI terbaik. F1 score-nya masih sekitar 0,06 di bawah RoBERTa, model fine-tuning dengan hasil terendah.
- **Efisiensi lokal:** Llama 3.1:8B (0-shot) sekitar 27 kali lebih lambat daripada IndoBERT. Latency Gemma 3:12B naik sampai 47,37 detik pada 25-shot.
- **Efisiensi API:** GPT-5.1 paling cepat, yaitu 1,12 detik pada 15-shot. Gemini 2.5 Flash berkisar antara 4,17 dan 4,98 detik.

---

## 3. F1 Score per Emosi

| Model | Anger | Fear | Happy | Love | Sad |
|---|---|---|---|---|---|
| **IndoBERT** | **0,80** | **0,79** | **0,90** | **0,90** | **0,81** |
| DistilBERT | 0,70 | 0,69 | 0,88 | 0,88 | 0,68 |
| mBERT | 0,62 | 0,56 | 0,84 | 0,85 | 0,74 |
| RoBERTa | 0,58 | 0,61 | 0,80 | 0,82 | 0,69 |
| GPT-5.1 (25-shot) | 0,66 | 0,44 | 0,76 | 0,77 | 0,57 |
| Gemini 2.5 Flash (15-shot) | 0,67 | 0,16 | 0,80 | 0,79 | 0,62 |
| Gemma 3:12B (5-shot) | 0,67 | 0,15 | 0,78 | 0,72 | 0,63 |
| Llama 3.1:8B (20-shot) | 0,61 | 0,25 | 0,71 | 0,66 | 0,55 |

IndoBERT unggul pada semua emosi. Fear paling sulit bagi Generative AI: skor tertingginya 0,45 dari GPT-5.1 (10-shot), dan beberapa model sama sekali tidak mengenalinya pada zero-shot.

Tabel precision, recall, dan F1 score untuk semua konfigurasi ada di Tabel 21 sampai 23 skripsi dan di halaman Hasil Analisis Model pada aplikasi.

---

## 4. Analisis Error

Kesalahan terbanyak GPT-5.1 (25-shot), dari 45 ulasan per emosi:

| Emosi sebenarnya | Diprediksi sebagai | Jumlah |
|---|---|---|
| Fear | Sad | 16 |
| Sad | Fear | 14 |
| Anger | Sad | 13 |
| Love | Happy | 12 |
| Fear | Anger | 11 |
| Happy | Love | 8 |

- **Fear, sad, dan anger** sering tertukar karena sama-sama negatif. Kekhawatiran pembeli sering disampaikan dengan nada marah atau kecewa.
- **Happy dan love** tertukar karena kosakatanya mirip.
- Contohnya, ulasan berlabel fear yang memuat kata "nyesel" diprediksi sebagai sad.

---

## 5. Pengaruh Jumlah Contoh Few-Shot

Pearson's correlation coefficient (r), dengan p-value di dalam kurung. Tanda * berarti signifikan pada tingkat 0,05.

| Model | F1 score | Accuracy | Latency | Throughput |
|---|---|---|---|---|
| Llama 3.1:8B | 0,89 (0,019)* | 0,89 (0,017)* | 0,90 (0,014)* | -0,89 (0,019)* |
| Gemini 2.5 Flash | 0,79 (0,063) | 0,81 (0,049)* | 0,82 (0,045)* | -0,81 (0,050) |
| GPT-5.1 | 0,80 (0,058) | 0,76 (0,077) | 0,68 (0,134) | -0,65 (0,164) |
| Gemma 3:12B | 0,04 (0,947) | -0,17 (0,746) | 0,98 (0,001)* | -0,89 (0,019)* |

- **Llama 3.1:8B dan Gemini 2.5 Flash:** lebih banyak contoh meningkatkan efektivitas, tetapi menurunkan efisiensi.
- **GPT-5.1:** cenderung membaik, tetapi belum signifikan. Kecepatannya relatif stabil.
- **Gemma 3:12B:** jauh lebih lambat tanpa peningkatan efektivitas.

---

## 6. Pemilihan Model Terbaik

IndoBERT dipilih karena unggul pada semua metrik efektivitas. DistilBERT lebih cepat, tetapi kualitas prediksi lebih penting untuk klasifikasi emosi, dan kecepatan IndoBERT masih memadai untuk aplikasi.

---

## 7. Kesimpulan

1. Generative AI mampu mengklasifikasikan emosi ulasan, tetapi efektivitasnya masih lebih rendah dan waktu inferensinya lebih lambat daripada model BERT hasil fine-tuning.
2. Menambah contoh few-shot memengaruhi sebagian model. Ada trade-off antara performa dan efisiensi, sehingga jumlah contoh perlu disesuaikan dengan kebutuhan.
3. IndoBERT berhasil diterapkan di aplikasi Streamlit dan dipublikasikan di Hugging Face.
