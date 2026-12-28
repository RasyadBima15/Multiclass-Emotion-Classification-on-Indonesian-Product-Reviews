# Fine-Tuning Model BERT

Pelatihan dilakukan di Google Colab dengan GPU T4, lewat `Full_Fine_Tuning_Model_BERT.ipynb`.

---

## 1. Model

| Nama | Model awal di Hugging Face |
|---|---|
| IndoBERT | `indobenchmark/indobert-base-p1` |
| DistilBERT | `cahya/distilbert-base-indonesian` |
| RoBERTa | `cahya/roberta-base-indonesian-522M` |
| mBERT | `google-bert/bert-base-multilingual-uncased` |

---

## 2. Label Encoding

| Anger | Fear | Happy | Love | Sad |
|---|---|---|---|---|
| 0 | 1 | 2 | 3 | 4 |

---

## 3. Data Preprocessing

1. **Tokenizing:** teks dipecah menjadi token dengan `AutoTokenizer`, diawali `[CLS]` dan diakhiri `[SEP]`.
2. **Padding dan truncating:** panjang teks disamakan menjadi 256 token.
3. **Masking dan generate ID:** token diubah menjadi input IDs dan attention mask.

---

## 4. Hyperparameter

Semua model memakai pengaturan yang sama supaya perbandingannya adil. Seluruh parameter model dilatih ulang.

| Parameter | Nilai |
|---|---|
| Maximum sequence length | 256 |
| Learning rate | 2 x 10^-6 |
| Batch size training dan validation | 8 |
| Maximum epoch | 20 |
| Weight decay | 0,3 |
| Dropout rate | 0,1 |
| Loss | Cross-entropy loss multiclass |
| Evaluation metric | Macro F1 score |
| Early stopping patience | 3 epoch |

---

## 5. Hasil Pelatihan

| Model | Berhenti di epoch | Epoch terbaik | Validation F1 terbaik | Waktu |
|---|---|---|---|---|
| IndoBERT | 14 | 11 | 0,78 | 1,28 jam |
| DistilBERT | 20 | 19 | 0,71 | 1,00 jam |
| mBERT | 20 | 19 | 0,71 | 2,00 jam |
| RoBERTa | 13 | 10 | 0,68 | 1,25 jam |

Pada semua model, validation loss mulai naik saat training loss masih turun. Ini tanda overfitting, sehingga model disimpan dari epoch dengan macro F1 score terbaik.

| Model | Validation loss terendah |
|---|---|
| IndoBERT | Epoch 4 |
| RoBERTa | Epoch 6 sampai 7 |
| DistilBERT | Epoch 8 |
| mBERT | Epoch 10 sampai 11 |

Grafik loss dan F1 score setiap epoch ada di `streamlit/assets/`.

---

## 6. Pengujian

Setiap folder model memuat:

| File | Isi |
|---|---|
| `test.ipynb` | Kode pengujian |
| `predictions.csv` | Prediksi, probabilitas, dan waktu setiap ulasan |
| `confusion_matrix_*.png` | Confusion matrix |

Pengujian dijalankan di komputer lokal dengan TensorFlow, satu ulasan setiap kali.

---

## 7. Model yang Dipublikasikan

IndoBERT diunggah ke Hugging Face lewat `push-model.ipynb`. Tiga model lainnya belum dipublikasikan.

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "Rasyy/indobert_multiclass_emotion_classifier_for_indonesian_e_commerce_reviews"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path)
```

Konfigurasi modelnya masih memakai nama `LABEL_0` sampai `LABEL_4`. Gunakan tabel label di bagian 2 untuk membacanya.
