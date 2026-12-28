# Aplikasi Streamlit

Aplikasi ada di `streamlit/app.py` dan bisa dicoba di <https://emo-cls-indonesian-e-commerce-pr-reviews.streamlit.app/>.

---

## 1. Halaman

| Halaman | Isi |
|---|---|
| Home | Tujuan aplikasi, dataset, dan daftar model |
| Hasil Analisis Model | Tabel metrik per emosi, peringkat model, waktu pelatihan, grafik loss, dan ringkasan model terbaik |
| Prediksi Teks Tunggal | Emosi satu ulasan beserta probabilitasnya |
| Prediksi Teks Massal | Prediksi dari file CSV atau Excel |

---

## 2. Prediksi Massal

File harus memiliki kolom `Customer Review`. Hasilnya:

- Distribusi emosi, latency, dan throughput
- WordCloud, 10 kata teratas, dan 5 contoh ulasan untuk setiap emosi
- Ringkasan penyebab emosi, serta rekomendasi untuk pembeli dan penjual

```mermaid
flowchart LR
    FILE["File CSV atau Excel"] --> BERT["IndoBERT memprediksi emosi"]
    BERT --> CHART["Grafik dan WordCloud"]
    BERT --> GPT["GPT-4.1 mini membuat ringkasan"]
```

> **Privasi:** kata yang sering muncul dan contoh ulasan, maksimal 5 per emosi, dikirim ke OpenAI untuk membuat ringkasan. Hindari mengunggah ulasan yang memuat data pribadi.

---

## 3. Model

IndoBERT diunduh dari Hugging Face saat aplikasi pertama kali dijalankan, lalu disimpan di cache Streamlit.

---

## 4. Konfigurasi

| Secret | Kegunaan |
|---|---|
| `OPENAI_API_KEY` | Ringkasan dan rekomendasi di halaman prediksi massal |

Di lokal, tulis di `.streamlit/secrets.toml`. Di Streamlit Community Cloud, isi lewat pengaturan Secrets. Tanpa secret ini, prediksi IndoBERT tetap berjalan, tetapi pesan error akan muncul.

---

## 5. Deployment

Aplikasi di Streamlit Community Cloud mengikuti branch `main`, dengan `streamlit/app.py` sebagai file utama. Grafik di halaman hasil diambil dari branch `main` di GitHub, jadi jangan mengganti nama file di `streamlit/assets/` tanpa mengubah alamatnya di `app.py`.

Folder `.devcontainer/` menyiapkan lingkungan yang sama di GitHub Codespaces.
