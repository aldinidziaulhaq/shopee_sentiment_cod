# Dashboard Analisis Sentimen Ulasan Shopee tentang Layanan COD

Dashboard Streamlit untuk proyek UAS NLP Kelompok 1. Aplikasi mengklasifikasikan sentimen (positif dan negatif) ulasan pengguna Shopee terkait fitur Cash on Delivery (COD) memakai TF-IDF unigram + bigram, lalu membandingkan **Multinomial Naive Bayes** dan **Logistic Regression**.

Seluruh pipeline berada di satu file, `app.py`: audit data, preprocessing, pelatihan, evaluasi, dan prediksi. Tidak ada skrip pelatihan terpisah dan tidak ada file model (`.pkl`). Model dilatih otomatis saat aplikasi dibuka, dan hanya memerlukan beberapa detik.

## Isi folder

```
shopee_cod_dashboard/
|-- app.py                                   Seluruh aplikasi
|-- Data_ulasan_Shopee_tentang_COD.csv       Dataset ulasan mentah
|-- cache_preprocessing_<hash>.csv           Cache hasil preprocessing (dibuat otomatis)
|-- requirements.txt
|-- README.md
`-- .streamlit/config.toml                   Tema
```

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

### Tentang file cache

Stemming Sastrawi lambat (sekitar 4 menit untuk seluruh data). Karena itu hasil preprocessing disimpan ke `cache_preprocessing_<hash>.csv`. Nama file memuat hash dari data dan kamus preprocessing, sehingga file dibuat ulang secara otomatis jika isi CSV atau kamus di `app.py` berubah. File yang sudah disertakan cocok dengan dataset ini, jadi aplikasi langsung siap. File ini aman dihapus; aplikasi akan membuatnya lagi pada pembukaan pertama (sekitar 4 menit).

## Kondisi data

Hasil audit pada `Data_ulasan_Shopee_tentang_COD.csv` (1.840 baris, kolom `userName`, `score`, `at`, `content`):

| Pemeriksaan | Hasil |
|---|---|
| Missing value | 0 |
| Baris atau komentar duplikat | 0 |
| Teks kosong | 0 |
| URL atau mention | 0 |
| Rating di luar 1-5, tanggal tidak valid | 0 |
| Komentar mengandung emoji | sekitar 330 (ditangani preprocessing) |

Struktur data sudah bersih sehingga tidak ada baris yang dibuang pada tahap pembersihan. Teksnya sendiri masih mentah (emoji, slang, singkatan, typo) dan dibersihkan oleh tahap preprocessing. Pemeriksaan yang sama dapat dilihat pada halaman **Kualitas dan Eksplorasi Data**, tab Kualitas Data.

Label sentimen diturunkan dari rating: 1-2 Negatif, 4-5 Positif, dan rating 3 (194 ulasan) dibuang. Tersisa 1.646 ulasan: 890 negatif dan 756 positif.

## Halaman dashboard

| Halaman | Isi |
|---|---|
| Ringkasan | Metrik utama, alur pipeline, perbandingan model, hasil uji McNemar |
| Kualitas dan Eksplorasi Data | Audit kualitas data, distribusi kelas dan rating, sebaran per tahun, panjang ulasan, kata dan bigram teratas, word cloud, tabel data dengan filter |
| Preprocessing | Demonstrasi tahap demi tahap pada teks bebas, statistik vocabulary sebelum dan sesudah |
| Evaluasi Model | Accuracy, precision, recall, F1 macro, confusion matrix, classification report, uji McNemar |
| Error Analysis | False positive dan false negative, kategori penyebab error, indikasi label noise, daftar salah prediksi yang bisa diunduh |
| Prediksi | Prediksi satu ulasan dengan probabilitas dan fitur berpengaruh, serta prediksi massal dari CSV |

## Pipeline

1. Audit dan pembersihan data (missing value, duplikat, teks kosong).
2. Pelabelan biner dari rating.
3. Preprocessing: cleaning (HTML, URL, mention, emoji, angka, simbol, huruf berulang), case folding, normalisasi slang, tokenizing, stopword removal dengan mempertahankan negasi dan kontras (tidak, bukan, belum, tanpa, jangan, kurang, tapi, namun), dan stemming Sastrawi.
4. Split 80:20 stratified (`random_state=42`) sebelum ekstraksi fitur, sehingga tidak ada data leakage.
5. TF-IDF unigram + bigram (`min_df=2`) yang di-fit hanya pada data latih.
6. GridSearchCV 5-fold stratified dengan skor macro F1: `C` untuk Logistic Regression dan `alpha` untuk Multinomial Naive Bayes.
7. Evaluasi pada data uji yang sama, uji McNemar, dan error analysis.

## Hasil

| Model | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---|---|---|---|
| Logistic Regression (C=10) | 0,8212 | 0,8223 | 0,8175 | 0,8189 |
| Multinomial Naive Bayes (alpha=0,3) | 0,8182 | 0,8232 | 0,8122 | 0,8146 |

Data latih 1.316 dan data uji 330. Uji McNemar menghasilkan p-value 1,0000 (12 dan 11 prediksi berbeda), sehingga selisih kedua model tidak signifikan secara statistik. Logistic Regression dipakai sebagai model utama karena F1 macro pada data uji sedikit lebih tinggi. Pada data uji terdapat 59 salah prediksi (24 false positive dan 35 false negative), dengan 17 di antaranya terindikasi label noise.

Angka dapat sedikit bergeser jika versi scikit-learn berbeda dari yang dipakai pada notebook.

## Deployment ke Streamlit Community Cloud

1. Unggah seluruh isi folder ke repositori GitHub, termasuk CSV dataset dan file `cache_preprocessing_<hash>.csv` agar aplikasi langsung cepat saat dibuka.
2. Buat aplikasi baru di Streamlit Community Cloud, pilih repositori, dan atur main file ke `app.py`.

## Keterbatasan

- Label diturunkan dari rating sehingga dapat mengandung label noise (misalnya ulasan berisi keluhan tetapi berating tinggi).
- Model bag-of-words belum memahami cakupan negasi dan kalimat kontras secara penuh.
- Sekitar 75 persen ulasan berasal dari tahun 2023, sehingga model condong ke pola bahasa periode tersebut.
- Kategori pada halaman Error Analysis ditentukan secara heuristik, sehingga bersifat indikatif.
- Perbaikan lanjutan yang disarankan: pembersihan label noise, penanganan negasi, atau model kontekstual seperti IndoBERT.
