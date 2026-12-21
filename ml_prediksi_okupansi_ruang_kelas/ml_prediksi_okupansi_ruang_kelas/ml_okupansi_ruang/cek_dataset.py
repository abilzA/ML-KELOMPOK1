
import pandas as pd

# Membaca dataset
df = pd.read_csv("data/demo_jadwal_ruang.csv")

print("=" * 50)
print("PEMERIKSAAN DATASET OKUPANSI RUANG KELAS")
print("=" * 50)

# 1. Ukuran dataset
print("\n1. UKURAN DATASET")
print("Jumlah baris:", len(df))
print("Jumlah kolom:", len(df.columns))

# 2. Informasi dataset
print("\n2. INFORMASI DATASET")
print(df.info())

# 3. Data kosong
print("\n3. DATA KOSONG")
print(df.isnull().sum())

# 4. Data duplikat
print("\n4. DATA DUPLIKAT")
print(df.duplicated().sum())

# 5. Distribusi status
print("\n5. DISTRIBUSI STATUS PENGGUNAAN")
print(df["status_penggunaan"].value_counts())

# 6. Rasio okupansi
df["rasio_okupansi"] = (
    df["jumlah_peserta"] / df["kapasitas_ruang"]
) * 100

print("\n6. STATISTIK RASIO OKUPANSI")
print(df["rasio_okupansi"].describe())

# 7. Peserta melebihi kapasitas
print("\n7. PESERTA MELEBIHI KAPASITAS")
print(
    df[df["jumlah_peserta"] > df["kapasitas_ruang"]]
)

print("\nPEMERIKSAAN SELESAI")
