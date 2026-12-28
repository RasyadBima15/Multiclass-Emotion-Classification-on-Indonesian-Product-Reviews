# Keputusan Teknis dan Riwayat

---

## 1. Keputusan

1. **Test set 225 ulasan, 45 per emosi**
   - Jumlahnya disesuaikan dengan batas 250 request per hari di Gemini 2.5 Flash, dan setiap emosi tetap seimbang.
   - Konsekuensinya, satu ulasan bernilai sekitar 0,44 poin akurasi. Selisih yang kecil antar-model belum tentu berarti.
2. **Macro F1 score sebagai metrik utama**
   - Setiap emosi mendapat bobot yang sama.
3. **Augmentasi untuk training set**
   - Mengurangi pengaruh jumlah data yang tidak seimbang antar-emosi.
4. **Hyperparameter yang sama untuk semua model BERT**
   - Perbandingan antar-model menjadi adil dan objektif.
5. **Jawaban Generative AI dalam JSON**
   - Label bisa dibaca otomatis tanpa menafsirkan kalimat.
6. **Contoh few-shot dari hasil EDA**
   - Contoh yang memuat kata paling sering muncul dianggap paling mewakili setiap emosi.
7. **IndoBERT untuk aplikasi**
   - Kualitas prediksinya terbaik dan kecepatannya masih memadai.

---

## 2. Saran Penelitian Selanjutnya

1. Memakai ulasan dari berbagai platform e-commerce atau sumber teks lain.
2. Menambah kategori emosi atau memakai klasifikasi multilabel.
3. Mencoba teknik prompting lain, seperti chain of thought atau self consistency.

---

## 3. Riwayat Singkat

| Waktu | Perubahan |
|---|---|
| Oktober sampai November 2025 | Penelitian, fine-tuning, inferensi, dan pembuatan aplikasi |
| Desember 2025 | Pembaruan data dan notebook |
| Januari 2026 | Perbaikan aplikasi Streamlit, serta ringkasan dan rekomendasi |
| Februari 2026 | Skripsi selesai |
| Desember 2026 | Perbaikan angka model terbaik di aplikasi dan penambahan dokumentasi |
