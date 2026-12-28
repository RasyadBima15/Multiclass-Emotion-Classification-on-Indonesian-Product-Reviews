# Pengujian Generative AI

---

## 1. Model

| Model | Cara menjalankan | Folder |
|---|---|---|
| GPT-5.1 | OpenAI API | `gpt5.1/` |
| Gemini 2.5 Flash | Google Gemini API | `gemini2.5-flash/` |
| Gemma 3 12B | Ollama di komputer lokal (`gemma3:12b`) | `gemma3/` |
| Llama 3.1 8B | Ollama di komputer lokal (`llama3.1`) | `llama3.1/` |

Setiap model diuji enam kali: zero-shot, lalu few-shot dengan 5, 10, 15, 20, dan 25 contoh.

---

## 2. Prompt

Setiap permintaan terdiri dari system prompt dan user prompt dalam bahasa Indonesia. User prompt memuat ulasan yang akan diklasifikasikan. Keseluruhan prompt berisi:

1. Peran model sebagai ahli analisis emosi.
2. Ciri setiap emosi, sesuai kriteria anotasi PRDECT-ID.
3. Contoh ulasan beserta jawabannya, khusus few-shot.
4. Format jawaban berupa JSON:

```json
{"emosi": "Happy"}
```

Ulasan yang dikirim adalah teks asli, bukan teks yang sudah dibersihkan.

---

## 3. Contoh Few-Shot

Contoh dipilih berdasarkan hasil exploratory data analysis, dengan melihat kata yang paling sering muncul pada setiap emosi. Pada 5-shot, setiap emosi diwakili satu ulasan:

| Emosi | Contoh |
|---|---|
| Fear | Barang tidak sesuai dengan yg di iklankan seperti nya bekas |
| Happy | pengiriman cepat, packing rapi, kualitas mantap |
| Anger | Barang Rusak , Ga Guna Sama Sekali ... Parah |
| Love | Bagus banget keyboardnya. Packing sangat aman karena double kardus. Warna juga keren. |
| Sad | Kecewa parah nggk berkah jualan gitu |

Tidak ada contoh few-shot yang sama dengan ulasan di test set. Prompt lengkap untuk setiap skenario ada di Lampiran 1 sampai 6 skripsi dan di notebook masing-masing.

---

## 4. Keluaran

`results_metrics_emotion.csv` di setiap folder memuat teks, label asli, prediksi, latency, serta pemakaian RAM dan VRAM. Untuk model API, jumlah token juga dicatat. Nama file untuk GPT-5.1 zero-shot adalah `results_metrics_emotion_openai.csv`.

Semua konfigurasi menghasilkan 225 prediksi dengan label yang valid.

---

## 5. Catatan Pengukuran Waktu

- Latency model API mencakup waktu jaringan. Jeda 5 detik antar-request, untuk menghindari batas request per menit, tidak ikut dihitung.
- Latency model lokal bergantung pada komputer yang dipakai. Request pertama lebih lama karena model harus dimuat dulu.
- Karena itu, latency API dan lokal tidak bisa dibandingkan secara langsung.

---

## 6. Di Luar Cakupan

Folder `gpt4.1-nano/` dan `gpt4.1-nano-fine-tuning/`, serta `convert-data-to-jsonl.py`, adalah percobaan tambahan. Hasilnya tidak termasuk dalam perbandingan skripsi.
