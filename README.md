# PLN Mobile Sentiment Analyzer

Proyek UAS Natural Language Processing (NLP) untuk mengklasifikasikan sentimen ulasan pengguna aplikasi **PLN Mobile** ke dalam tiga kelas: **negatif, netral, dan positif**.

Sistem menggunakan preprocessing teks bahasa Indonesia, representasi fitur **TF-IDF unigram-bigram**, dan classifier **Linear Support Vector Machine (Linear SVM)**. Aplikasi demo dibangun menggunakan Streamlit dan menyediakan fitur pencatatan feedback pengguna sebagai data koreksi.

## 1. Fitur utama

- Klasifikasi sentimen ulasan PLN Mobile menjadi negatif, netral, atau positif.
- Preprocessing teks bahasa Indonesia, termasuk normalisasi kata tidak baku dan penanganan negasi.
- Ekstraksi fitur menggunakan TF-IDF unigram-bigram.
- Perbandingan Logistic Regression dan Linear SVM pada data validasi.
- Pencatatan feedback pengguna untuk mengoreksi prediksi.
- Eksperimen pelatihan ulang menggunakan data feedback yang telah dikoreksi.
- Pengujian waktu respons model.

## 2. Demo aplikasi

Aplikasi menyediakan kolom input ulasan dan menampilkan hasil klasifikasi sentimen.

![Halaman utama aplikasi](docs/screenshots/01_aplikasi_utama.webp)

### Contoh hasil prediksi positif

![Hasil prediksi positif](docs/screenshots/02_hasil_prediksi_positif.webp)

### Contoh hasil prediksi negatif

![Hasil prediksi negatif](docs/screenshots/03_hasil_prediksi_negatif.webp)

### Contoh ulasan informasi tagihan

![Hasil prediksi untuk ulasan informasi tagihan](docs/screenshots/04_hasil_prediksi_ulasan_tagihan.webp)

### Feedback pengguna

Pengguna dapat memilih apakah hasil prediksi sudah sesuai. Jika tidak sesuai, label koreksi digunakan dalam eksperimen pelatihan ulang setelah melalui proses validasi.

![Form feedback pengguna](docs/screenshots/05_form_feedback_pengguna.webp)

![Feedback berhasil disimpan](docs/screenshots/06_feedback_berhasil_disimpan.webp)

> Catatan: feedback hanya dicatat oleh aplikasi. Model tidak belajar secara otomatis ketika pengguna mengirim feedback. Pelatihan ulang dilakukan secara terpisah dengan `train_model_feedback.py`.

## 3. Alur pipeline NLP

```mermaid
flowchart TD
    A["Ulasan publik Google Play"] --> B["Pengumpulan data"]
    B --> C["Pembersihan dan preprocessing teks"]
    C --> D["Weak labeling berdasarkan rating"]
    D --> E["Pembagian data train, validation, test"]
    E --> F["TF-IDF unigram-bigram"]
    F --> G["Pelatihan Logistic Regression dan Linear SVM"]
    G --> H["Pemilihan model berdasarkan Macro-F1 validation"]
    H --> I["Evaluasi pada test set"]
    I --> J["Model dan artefak evaluasi"]
    J --> K["Aplikasi Streamlit"]
    K --> L["Prediksi sentimen"]
    L --> M["Feedback pengguna"]
    M --> N["Validasi label koreksi"]
    N --> O["Eksperimen pelatihan ulang"]
```

## 4. Metodologi

### 4.1 Pengumpulan dan pelabelan data

Data berasal dari ulasan publik Google Play untuk aplikasi PLN Mobile.

- Package ID: `com.icon.pln123`
- Bahasa/negara scraping: `id/id`
- Jendela pengambilan data: 45 hari
- Target pengambilan: maksimal 150 ulasan terbaru untuk setiap rating 1 sampai 5.

Label awal menggunakan pendekatan *weak labeling* berdasarkan rating:

| Rating | Label sentimen |
|---|---|
| 1-2 | Negatif |
| 3 | Netral |
| 4-5 | Positif |

Label berbasis rating tidak selalu menggambarkan isi teks secara tepat. Karena itu, hasil evaluasi perlu mempertimbangkan potensi noise pada label.

### 4.2 Preprocessing

Tahap preprocessing mencakup:

1. Menghapus URL, email, nomor telepon, dan angka panjang.
2. Normalisasi Unicode dan mengubah teks menjadi huruf kecil.
3. Mengurangi karakter berulang.
4. Normalisasi kata tidak baku menggunakan kamus slang.
5. Menghapus stopword terbatas.
6. Mempertahankan kata negasi dan menggabungkannya dengan kata berikutnya untuk membantu menangkap konteks.

### 4.3 Ekstraksi fitur

TF-IDF menggunakan konfigurasi berikut:

- `ngram_range=(1, 2)`
- `min_df=2`
- `max_df=0.95`
- `sublinear_tf=True`
- `norm="l2"`

Vectorizer hanya di-fit pada data training untuk mencegah kebocoran informasi dari validation dan test set.

### 4.4 Pemodelan

Dua algoritma dibandingkan, yaitu Logistic Regression dan Linear SVM. Pemilihan model dan nilai parameter `C` dilakukan berdasarkan Macro-F1 pada validation set. Evaluasi akhir menggunakan test set yang terpisah.

## 5. Hasil evaluasi model baseline

Ringkasan dataset dan model:

| Komponen | Hasil |
|---|---:|
| Dataset olahan | 747 ulasan |
| Data training | 517 |
| Data validation | 114 |
| Data testing | 116 |
| Fitur TF-IDF | 1.084 |
| Model terpilih | Linear SVM |
| Parameter C | 2.0 |

Metrik evaluasi pada test set:

| Metrik | Nilai |
|---|---:|
| Accuracy | 64,66% |
| Macro-F1 | 58,23% |
| Weighted-F1 | 61,50% |

### 5.1 Confusion matrix

Baris menunjukkan label aktual, sedangkan kolom menunjukkan hasil prediksi.

![Confusion matrix test set](artifacts/confusion_matrix_test.png)

| Aktual \ Prediksi | Negatif | Netral | Positif |
|---|---:|---:|---:|
| Negatif | 31 | 5 | 5 |
| Netral | 21 | 6 | 4 |
| Positif | 5 | 1 | 38 |

Model paling banyak mengklasifikasikan dengan benar kelas positif (38 data) dan negatif (31 data). Kelas netral masih menjadi tantangan. Sebanyak 21 data netral diprediksi sebagai negatif. Hal ini menunjukkan model masih kesulitan membedakan ulasan netral dari ulasan negatif.

## 6. Eksperimen feedback pengguna

Eksperimen menguji dampak penambahan data koreksi dari feedback pengguna ke data training. Data feedback yang digunakan berasal dari `artifacts/feedback_log_v2.csv`. Hanya feedback berstatus `Tidak sesuai` dengan label koreksi valid yang digunakan.

### 6.1 Jumlah data

| Komponen | Jumlah |
|---|---:|
| Training awal | 517 |
| Feedback valid ditambahkan | 2 |
| Training setelah feedback | 519 |

### 6.2 Perbandingan evaluasi

| Metrik | Baseline | Model feedback |
|---|---:|---:|
| Accuracy | 64,66% | 64,66% |
| Macro-F1 | 58,23% | 58,15% |
| Weighted-F1 | 61,50% | 61,33% |

### 6.3 Pemeriksaan prediksi pada data koreksi

| Label koreksi | Prediksi baseline | Prediksi setelah feedback |
|---|---|---|
| Negatif | Netral | Negatif |
| Netral | Positif | Netral |

Pada dua contoh koreksi, model setelah feedback menghasilkan prediksi yang sesuai dengan label koreksi. Namun, metrik agregat pada test set tidak meningkat. Accuracy tetap sama, sedangkan Macro-F1 dan Weighted-F1 sedikit menurun.

Temuan ini menunjukkan bahwa penambahan dua contoh koreksi dapat memperbaiki prediksi pada contoh tertentu, tetapi belum cukup untuk meningkatkan generalisasi model pada test set. Diperlukan lebih banyak data koreksi yang representatif dan seimbang untuk menguji dampak feedback secara lebih kuat.

## 7. Pengujian waktu respons

Pengujian sebelumnya pada environment virtual dengan Python 3.13.3 dan scikit-learn 1.8.0 menghasilkan:

| Pengukuran | Waktu |
|---|---:|
| Rata-rata | 0,435 ms |
| Tercepat | 0,373 ms |
| Terlama | 0,550 ms |

Nilai tersebut berasal dari lima pengujian dan dapat berubah sesuai perangkat, beban sistem, serta kondisi eksekusi. Cantumkan konfigurasi perangkat ketika menggunakan angka ini dalam laporan.

## 8. Struktur proyek

```text
PLN_Mobile_Project_UAS_NLP/
├── app.py
├── scrape_pln.py
├── nlp_utils.py
├── step2_build_dataset.py
├── train_model.py
├── train_model_feedback.py
├── uji_waktu_respons.py
├── inspect_artifacts.py
├── requirements.txt
├── README.md
├── data/
├── artifacts/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   ├── model_bundle.joblib
│   ├── model_bundle_feedback.joblib
│   ├── test_evaluation.json
│   ├── confusion_matrix_test.png
│   ├── feedback_log_v2.csv
│   ├── feedback_experiment.json
│   └── ...
└── docs/
    └── screenshots/
```

Nama atau ketersediaan artefak dapat berbeda sesuai hasil eksekusi proyek. Jangan menghapus artefak evaluasi yang digunakan sebagai dasar laporan.

## 9. Instalasi dan menjalankan aplikasi

Disarankan menggunakan Python 3.13 untuk menyesuaikan model yang disimpan dengan scikit-learn 1.8.0.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika aktivasi environment diblokir oleh PowerShell, gunakan interpreter secara langsung:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jalankan aplikasi:

```powershell
python -m streamlit run app.py
```

### Menjalankan eksperimen

Melatih dan mengevaluasi model baseline:

```powershell
python train_model.py
```

Menjalankan eksperimen feedback:

```powershell
python train_model_feedback.py
```

Mengukur waktu respons:

```powershell
python uji_waktu_respons.py
```

Melihat ringkasan artefak:

```powershell
python inspect_artifacts.py
```

## 10. Catatan reproduksibilitas dan keterbatasan

- Gunakan versi Python dan scikit-learn yang kompatibel dengan model Joblib.
- Jangan melakukan fit vectorizer pada validation atau test set.
- Feedback tidak memperbarui model secara otomatis.
- Penambahan dua data feedback belum meningkatkan metrik agregat test set.
- Weak labeling berdasarkan rating berpotensi menghasilkan label yang tidak sesuai dengan isi ulasan.
- Sampel yang diambil dengan target per rating tidak otomatis mewakili distribusi seluruh ulasan PLN Mobile.
- Hasil waktu respons bergantung pada perangkat dan environment.
- Periksa data mentah dan log feedback sebelum mengunggah repository ke publik. Jangan sertakan data pribadi atau informasi rahasia.

## 11. Kesimpulan

Proyek berhasil membangun sistem analisis sentimen ulasan PLN Mobile dengan preprocessing bahasa Indonesia, TF-IDF, dan Linear SVM. Model baseline memperoleh accuracy 64,66%, Macro-F1 58,23%, dan Weighted-F1 61,50% pada test set.

Eksperimen feedback menunjukkan bahwa koreksi pengguna dapat memperbaiki prediksi pada contoh yang dikoreksi. Namun, penambahan dua data feedback belum meningkatkan performa agregat pada test set. Sistem ini dapat dikembangkan dengan memperbanyak data berlabel manual, meningkatkan representasi kelas netral, dan mengevaluasi model menggunakan data uji yang lebih beragam.

---

**Proyek UAS NLP | PLN Mobile Sentiment Analyzer**
