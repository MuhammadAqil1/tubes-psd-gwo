# Dashboard Tubes PSD — Binary GWO Dermatology

Dashboard interaktif Streamlit untuk proyek **Seleksi Fitur Menggunakan Grey Wolf Optimizer untuk Mereduksi Dimensi dan Mempertahankan Akurasi Klasifikasi Penyakit Eritemato-Skuamosa pada Dataset Dermatology** (Prodi Sains Data, ITERA, 2026).

## Fitur Utama
1. **Ringkasan Eksekutif** — KPI utama, pencapaian kriteria keberhasilan, analisis efisiensi, dan alur CRISP-DM.
2. **EDA & Preprocessing** — Distribusi 6 kelas penyakit, analisis usia, heatmap korelasi 34 fitur, dan strategi anti-leakage.
3. **Algoritma GWO & 10 Run** — Arsitektur Binary GWO, kurva konvergensi, performa per-run (seed 42–51), dan inspeksi subset fitur.
4. **Analisis Fitur & Error** — Frekuensi pemilihan fitur, profil penanda klinis/histopatologi per kelas, confusion matrix agregat, dan uji Wilcoxon.
5. **Simulasi GWO Live** — Eksperimen interaktif Binary GWO + Decision Tree dengan parameter kustom.
6. **Prototype Prediksi ESD** — Prediksi penyakit berbasis Decision Tree beserta distribusi probabilitas dan aturan pohon keputusan.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push repositori ini ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan klik **New app**.
3. Pilih repositori, branch `main`, dan **Main file path**: `app.py`.
4. Klik **Deploy!**.
