# Dashboard Analisis Sentimen Mangatoon

## Menjalankan secara lokal
1. Install Python.
2. Buka terminal pada folder proyek.
3. Jalankan: `pip install -r requirements.txt`
4. Jalankan: `streamlit run app.py`

## Deploy melalui Streamlit Community Cloud
1. Upload `app.py` dan `requirements.txt` ke repository GitHub.
2. Buka https://share.streamlit.io/ dan masuk dengan GitHub.
3. Pilih repository, branch `main`, dan file utama `app.py`.
4. Tekan Deploy.

## Catatan
Dashboard ini menggunakan angka ringkasan hasil notebook. Untuk menampilkan tabel komentar, unggah CSV hasil preprocessing melalui halaman Dataset & Rating. Grafik SHAP asli belum ditampilkan; halaman SHAP menjelaskan konfigurasi model dan menerima arsip artefak sebagai langkah persiapan.
