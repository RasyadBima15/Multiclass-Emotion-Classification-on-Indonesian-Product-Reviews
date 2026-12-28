# Klasifikasi Emosi Ulasan Produk E-Commerce Berbahasa Indonesia

Repository ini berisi data, kode, hasil, dan aplikasi dari skripsi:

> **Analisis Performa Zero-shot dan Few-shot Learning Model Generative AI Dibandingkan dengan Fine-Tuning Model Berbasis BERT dalam Klasifikasi Emosi Ulasan Produk E-commerce Berbahasa Indonesia**
>
> Rasyad Bimasatya, Program Studi Sistem Informasi, Universitas Hasanuddin, 2026

[Coba aplikasinya](https://emo-cls-indonesian-e-commerce-pr-reviews.streamlit.app/) | [Model IndoBERT di Hugging Face](https://huggingface.co/Rasyy/indobert_multiclass_emotion_classifier_for_indonesian_e_commerce_reviews)

![Halaman hasil analisis di aplikasi](docs/images/aplikasi.png)

## Latar Belakang

Pertumbuhan e-commerce di Indonesia membuat ulasan produk semakin banyak dan sulit dianalisis secara manual. Fine-tuning model BERT terbukti efektif, tetapi membutuhkan banyak data berlabel dan sumber daya komputasi. Generative AI lebih fleksibel lewat zero-shot dan few-shot learning, tetapi performanya pada ulasan berbahasa Indonesia masih perlu dievaluasi.

Penelitian ini membandingkan kedua pendekatan dari sisi **efektivitas** (precision, recall, F1 score, accuracy) dan **efisiensi** (latency, throughput).

## Hasil Utama

IndoBERT hasil fine-tuning mencapai performa tertinggi, dengan accuracy dan F1 score macro average 84%. Model Generative AI terbaik mencapai 64%.

| Model | Accuracy | F1 score macro | Latency (detik/sampel) |
|---|---|---|---|
| **IndoBERT (fine-tuning)** | **0,84** | **0,84** | 0,180 (lokal) |
| DistilBERT (fine-tuning) | 0,77 | 0,77 | 0,093 (lokal) |
| mBERT (fine-tuning) | 0,73 | 0,72 | 0,170 (lokal) |
| RoBERTa (fine-tuning) | 0,70 | 0,70 | 0,163 (lokal) |
| GPT-5.1 (25-shot) | 0,64 | 0,64 | 1,40 (API) |
| Gemini 2.5 Flash (15-shot) | 0,64 | 0,60 | 4,87 (API) |
| Gemma 3:12B (5-shot) | 0,63 | 0,59 | 6,84 (lokal) |
| Llama 3.1:8B (20-shot) | 0,57 | 0,55 | 5,86 (lokal) |

Untuk Generative AI, tabel ini memuat jumlah contoh dengan hasil terbaik dari setiap model. Semua model diuji dengan 225 ulasan, 45 untuk setiap emosi.

### Jawaban atas Rumusan Masalah

1. **Performa:** Generative AI mampu mengklasifikasikan emosi, tetapi efektivitasnya masih di bawah model BERT hasil fine-tuning, khususnya IndoBERT. Waktu inferensinya juga lebih lambat.
2. **Pengaruh few-shot:** menambah contoh meningkatkan efektivitas Llama 3.1:8B dan Gemini 2.5 Flash, tetapi menurunkan efisiensinya.
3. **Implementasi:** IndoBERT diterapkan di aplikasi Streamlit dan dipublikasikan di Hugging Face.

Tabel lengkap dan analisisnya ada di [dokumen hasil](docs/results.md).

## Tahapan Penelitian

**Jalur 1: fine-tuning model berbasis BERT** (IndoBERT, DistilBERT, RoBERTa, dan mBERT)

![Tahapan penelitian fine-tuning model berbasis BERT](docs/images/alur-fine-tuning.png)

**Jalur 2: zero-shot dan few-shot learning** (Llama 3.1:8B, Gemma 3:12B, GPT-5.1, dan Gemini 2.5 Flash)

![Tahapan penelitian zero-shot dan few-shot learning](docs/images/alur-generative-ai.png)

Data yang dipakai adalah PRDECT-ID, ulasan produk Tokopedia dengan lima emosi: anger, fear, happy, love, dan sad.

## Menjalankan Aplikasi di Lokal

Kebutuhan: Python 3.11 dan koneksi internet untuk mengunduh model saat pertama kali dijalankan.

1. Clone repository. Riwayat git-nya besar, jadi cukup ambil versi terakhir:

   ```bash
   git clone --depth 1 https://github.com/RasyadBima15/Multiclass-Emotion-Classification-on-Indonesian-Product-Reviews.git
   cd Multiclass-Emotion-Classification-on-Indonesian-Product-Reviews
   ```

2. Pasang dependency:

   ```bash
   pip install -r streamlit/requirements.txt
   ```

3. Buat file `.streamlit/secrets.toml` untuk fitur ringkasan dan rekomendasi. File ini belum masuk `.gitignore`, jadi jangan sampai ikut di-commit:

   ```toml
   OPENAI_API_KEY = "<API key Anda>"
   ```

4. Jalankan aplikasi:

   ```bash
   streamlit run streamlit/app.py
   ```

Buka `http://localhost:8501`. Untuk menjalankan ulang penelitiannya, ikuti [panduan reproduksi](docs/setup-and-reproduction.md).

## Struktur Folder

```
Full_Fine_Tuning_Model_BERT.ipynb   persiapan data dan fine-tuning empat model BERT
indobenchmark_indobert-base-p1/     pengujian IndoBERT
cahya_distilbert-base-indonesian/   pengujian DistilBERT
cahya_roberta-base-indonesian-522M/ pengujian RoBERTa
google-bert_bert-base-multilingual-uncased/  pengujian mBERT
gpt5.1/, gemini2.5-flash/           pengujian model lewat API
gemma3/, llama3.1/                  pengujian model lokal lewat Ollama
Result/code.ipynb                   grafik perbandingan dan korelasi
streamlit/                          aplikasi web
test_llm.csv                        225 ulasan uji
docs/                               dokumentasi lengkap
```

## Dokumentasi

| Dokumen | Isi |
|---|---|
| [Metodologi](docs/methodology.md) | Rumusan masalah, tahapan, metrik, dan instrumen penelitian |
| [Dataset](docs/dataset.md) | Sumber data, EDA, pembagian, dan augmentasi |
| [Fine-tuning BERT](docs/fine-tuning.md) | Preprocessing, hyperparameter, dan proses pelatihan |
| [Generative AI](docs/generative-ai.md) | Prompt, contoh few-shot, dan cara pengujian |
| [Hasil](docs/results.md) | Efektivitas, efisiensi, analisis error, dan korelasi |
| [Aplikasi Streamlit](docs/streamlit-app.md) | Halaman, fitur, dan deployment |
| [Panduan reproduksi](docs/setup-and-reproduction.md) | Menjalankan ulang pelatihan dan pengujian |
| [Keputusan teknis](docs/changelog-and-decisions.md) | Alasan di balik pilihan penelitian dan saran lanjutan |

## Sumber Data

- **PRDECT-ID:** Sutoyo et al. (2022), *Data in Brief*, <https://doi.org/10.1016/j.dib.2022.108554>. Ikuti ketentuan dataset aslinya kalau ingin memakainya kembali.
- **Tesaurus Bahasa Indonesia Pusat Bahasa:** Qodratillah et al. (2008), diubah ke format JSON untuk augmentasi.

## Sitasi

```
Bimasatya, R. (2026). Analisis Performa Zero-shot dan Few-shot Learning Model Generative AI
Dibandingkan dengan Fine-Tuning Model Berbasis BERT dalam Klasifikasi Emosi Ulasan Produk
E-commerce Berbahasa Indonesia. Skripsi. Universitas Hasanuddin, Makassar.
```
