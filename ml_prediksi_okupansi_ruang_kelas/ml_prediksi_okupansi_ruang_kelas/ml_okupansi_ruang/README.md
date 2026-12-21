# Prediksi Penggunaan Ruang Kelas Kampus (Project Akhir ML)

Prototipe Machine Learning untuk membantu pengelola ruang dan mahasiswa memperkirakan tingkat kepadatan penggunaan ruang kelas (`Rendah`, `Sedang`, `Tinggi`) serta memberikan saran penyesuaian ruang atau jam alternatif.

## Cara Menjalankan
1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Letakkan dataset CSV nyata kalian di `data/jadwal_ruang.csv` dengan kolom:
   `hari, jam_mulai, durasi_jam, kapasitas_ruang, jumlah_peserta, jenis_kegiatan, status_penggunaan`
   *(Jika file belum tersedia, skrip akan otomatis membuat data simulasi demo berlabel peringatan agar alur kode tetap bisa dicoba.)*
3. Latih dan evaluasi model:
   ```bash
   python train_model.py
   ```
   Output: 3 grafik EDA, confusion matrix, `outputs/evaluasi.json`, dan `model_okupansi.joblib`.
4. Jalankan prototipe web:
   ```bash
   streamlit run app.py
   ```

## Catatan Akademik
- Split data latih & uji dilakukan **sebelum** preprocessing (`StandardScaler` dan `OneHotEncoder` di dalam `Pipeline`) untuk menghindari *data leakage*.
- Evaluasi membandingkan 1 baseline (`DummyClassifier`) dan 2 algoritma (`LogisticRegression`, `RandomForestClassifier`) menggunakan Accuracy dan Macro F1-Score.
