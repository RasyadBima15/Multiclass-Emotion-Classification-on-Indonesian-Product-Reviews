# Metodologi

Ringkasan Bab I dan Bab II skripsi.

---

## 1. Rumusan Masalah

1. Bagaimana performa zero-shot dan few-shot learning pada Generative AI serta fine-tuning model berbasis BERT dalam klasifikasi emosi ulasan produk e-commerce berbahasa Indonesia, dari sisi efektivitas dan efisiensi?
2. Bagaimana pengaruh penambahan contoh few-shot terhadap efektivitas dan efisiensi model Generative AI?
3. Bagaimana mengimplementasikan model terbaik ke dalam sebuah website?

---

## 2. Batasan Masalah

- **Data:** terbatas pada PRDECT-ID.
- **Emosi:** lima label, yaitu anger, fear, happy, love, dan sad.
- **Generative AI:** Llama 3.1:8B dan Gemma 3:12B melalui Ollama, serta GPT-5.1 dan Gemini 2.5 Flash melalui API.
- **Model berbasis BERT:** IndoBERT, DistilBERT, RoBERTa, dan mBERT.
- **Evaluasi:** efektivitas dan efisiensi.

---

## 3. Tahapan Penelitian

Penelitian ini kuantitatif dan memiliki dua jalur eksperimen. Keduanya diuji dengan test set yang sama.

### Jalur 1: Fine-Tuning Model Berbasis BERT

![Tahapan fine-tuning model berbasis BERT](images/alur-fine-tuning.png)

### Jalur 2: Zero-Shot dan Few-Shot Learning

![Tahapan zero-shot dan few-shot learning](images/alur-generative-ai.png)

Setelah evaluasi, model terbaik dipilih, dipublikasikan, dan diterapkan di aplikasi web.

---

## 4. Metrik Evaluasi

| Aspek | Metrik | Arti |
|---|---|---|
| Efektivitas | Precision | Ketepatan prediksi pada setiap emosi |
| | Recall | Kemampuan menemukan semua ulasan pada setiap emosi |
| | F1 score | Keseimbangan precision dan recall |
| | Accuracy | Proporsi prediksi yang benar |
| Efisiensi | Latency | Rata-rata waktu per sampel, dalam detik |
| | Throughput | Jumlah prediksi per menit |

**Macro F1 score** adalah metrik utama, karena setiap emosi mendapat bobot yang sama.

---

## 5. Analisis Korelasi

Pearson's correlation coefficient mengukur hubungan jumlah contoh few-shot dengan F1 score, accuracy, latency, dan throughput. Tingkat signifikansinya 0,05, dan perhitungannya memakai SciPy.

---

## 6. Instrumen Penelitian

Penelitian dilakukan di Laboratorium Rekayasa Perangkat Lunak, Program Studi Sistem Informasi, Universitas Hasanuddin.

| Perangkat keras | Spesifikasi |
|---|---|
| Sistem operasi | Windows 11 |
| Prosesor | Intel Core i7-8850H, 2,60 GHz |
| RAM | 16 GB |
| GPU | NVIDIA Quadro P1000 |

| Perangkat lunak | Kegunaan |
|---|---|
| Google Colaboratory | Fine-tuning dengan GPU |
| Visual Studio Code | Evaluasi model dan inferensi Generative AI |
| PyTorch, Transformers | Fine-tuning |
| TensorFlow | Pengujian model BERT |
| Ollama | Menjalankan Llama dan Gemma secara lokal |
| OpenAI, Google Gen AI SDK | Akses GPT-5.1 dan Gemini 2.5 Flash |
| Googletrans | Back translation |
| Scikit-learn, SciPy | Pembagian data, metrik, dan korelasi |
| Streamlit | Aplikasi web |
