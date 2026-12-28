# Panduan Reproduksi

Untuk menjalankan aplikasinya saja, ikuti [README](../README.md).

---

## 1. Kebutuhan

| Bagian | Kebutuhan |
|---|---|
| Fine-tuning | Google Colab dengan GPU T4 dan Google Drive |
| Pengujian BERT | Python dengan TensorFlow dan GPU NVIDIA |
| GPT-5.1 dan Gemini | API key, dengan biaya sesuai pemakaian |
| Gemma dan Llama | [Ollama](https://ollama.com) |

---

## 2. Fine-Tuning

1. Unggah `PRDECT-ID Dataset.csv` dan `Tesaurus Bahasa Indonesia Pusat Bahasa.json` ke `MyDrive/Dataset Emotion Classification/`.
2. Buka `Full_Fine_Tuning_Model_BERT.ipynb` di Colab dan pilih GPU T4.
3. Jalankan dari atas sampai bagian Data Augmentation. Back translation memakan waktu sekitar dua jam.
4. Pastikan data latih yang dimuat adalah hasil langkah 3, bukan `train.csv` dari repository.
5. Jalankan bagian model yang diinginkan, lalu simpan modelnya.

Total waktu pelatihan keempat model sekitar 5,5 jam. Augmentasi memakai pilihan acak dan layanan terjemahan, jadi hasilnya bisa sedikit berbeda.

---

## 3. Pengujian Model BERT

1. Pasang dependency:

   ```bash
   pip install tensorflow "transformers<5" pandas scikit-learn matplotlib seaborn psutil nvidia-ml-py
   ```

2. Simpan model hasil pelatihan di folder yang dibaca `test.ipynb`, misalnya `../../indobert`.
3. Jalankan `test.ipynb` di folder model tersebut.

---

## 4. Pengujian Generative AI

1. Pasang dependency:

   ```bash
   pip install openai google-genai python-dotenv requests pandas scikit-learn matplotlib seaborn psutil nvidia-ml-py
   ```

2. Untuk GPT dan Gemini, buat file `.env` di folder utama. File ini sudah ada di `.gitignore`:

   ```env
   OPENAI_API_KEY=<API key OpenAI>
   GEMINI_API_KEY=<API key Gemini>
   ```

3. Untuk Gemma dan Llama, unduh modelnya dan pastikan Ollama berjalan:

   ```bash
   ollama pull gemma3:12b
   ollama pull llama3.1
   ```

4. Jalankan notebook di folder `zero-shot/` atau `few-shot/`.

---

## 5. Grafik Perbandingan

`Result/code.ipynb` membuat semua grafik dan menghitung korelasi. Angkanya ditulis langsung di notebook, jadi perbarui secara manual kalau hasil pengujian berubah. Tabel di `streamlit/app.py` juga perlu disesuaikan.

---

## 6. Masalah Umum

| Masalah | Yang perlu diperiksa |
|---|---|
| Tidak dapat terhubung ke Ollama | Ollama harus berjalan di `http://localhost:11434` |
| Back translation sering gagal | `googletrans` adalah layanan tidak resmi. Teks yang gagal dilewati, dan kekurangannya diisi dengan synonym replacement |
| `test_llm.csv` tidak ditemukan | Jalankan notebook dari foldernya sendiri |
| Kelas TensorFlow tidak ditemukan di Transformers | Dukungan TensorFlow dihapus di versi 5, pakai versi 4 |
