
"""
Pelatihan Machine Learning:
Prediksi Penggunaan Ruang Kelas Kampus

Kelompok 12 - Teknik Informatika Universitas Bengkulu

Model:
1. Dummy Classifier (Baseline)
2. Logistic Regression
3. Random Forest

Kontribusi:
- Prediksi tingkat penggunaan ruang.
- Penjelasan hasil prediksi.
- Rekomendasi slot dan ruang alternatif.
"""

import os
import json
import joblib
import warnings
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")


# =====================================================
# 1. KONFIGURASI
# =====================================================

DATA_PATH = "data/dataset_ruang_kelas.csv"
MODEL_PATH = "model_okupansi.joblib"

OUTPUT_DIR = "outputs"
EDA_DIR = os.path.join(OUTPUT_DIR, "eda")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "hari",
    "jam_mulai",
    "durasi_jam",
    "kapasitas_ruang",
    "jenis_kegiatan"
]

TARGET = "status_penggunaan"

NUMERIC_FEATURES = [
    "jam_mulai",
    "durasi_jam",
    "kapasitas_ruang"
]

CATEGORICAL_FEATURES = [
    "hari",
    "jenis_kegiatan"
]


# =====================================================
# 2. MEMUAT DATASET
# =====================================================

print("=" * 60)
print("PREDIKSI PENGGUNAAN RUANG KELAS")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

# Membaca CSV dengan encoding yang menangani BOM
df = pd.read_csv(
    DATA_PATH,
    sep=None,
    engine="python",
    encoding="utf-8-sig"
)

# Membersihkan nama kolom dari spasi dan karakter BOM
df.columns = (
    df.columns
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)

print("\n[INFO] Dataset berhasil dimuat.")
print("Jumlah baris awal:", len(df))
print("Kolom:", df.columns.tolist())


# =====================================================
# 3. VALIDASI DATASET
# =====================================================

required_columns = [
    "hari",
    "jam_mulai",
    "durasi_jam",
    "kapasitas_ruang",
    "jumlah_peserta",
    "jenis_kegiatan"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom berikut belum tersedia: {missing_columns}"
    )

# Membersihkan teks
for col in ["hari", "jenis_kegiatan"]:
    df[col] = df[col].astype(str).str.strip()

# Mengubah kolom numerik
numeric_columns = [
    "jam_mulai",
    "durasi_jam",
    "kapasitas_ruang",
    "jumlah_peserta"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Menghapus data kosong
jumlah_awal = len(df)

df = df.dropna(
    subset=required_columns
).copy()

print(
    "\n[INFO] Baris yang dihapus karena data kosong:",
    jumlah_awal - len(df)
)

# Memastikan nilai data masuk akal
df = df[
    (df["kapasitas_ruang"] > 0)
    & (df["jumlah_peserta"] >= 0)
    & (df["durasi_jam"] > 0)
    & (df["jam_mulai"] >= 0)
].copy()

if len(df) < 30:
    raise ValueError(
        "Jumlah data terlalu sedikit untuk proses pelatihan."
    )

# Memastikan kategori hari sesuai
hari_valid = [
    "Senin", "Selasa", "Rabu", "Kamis", "Jumat"
]

df = df[
    df["hari"].isin(hari_valid)
].copy()

if len(df) < 30:
    raise ValueError(
        "Data valid kurang dari 30 baris setelah pembersihan."
    )

print("[OK] Validasi dataset berhasil.")
print("Jumlah data valid:", len(df))


# =====================================================
# 4. MENGHITUNG TINGKAT OKUPANSI
# =====================================================

df["rasio_okupansi"] = (
    df["jumlah_peserta"] /
    df["kapasitas_ruang"]
)

df["persentase_okupansi"] = (
    df["rasio_okupansi"] * 100
)


def kategori_penggunaan(rasio):

    if rasio < 0.45:
        return "Rendah"

    elif rasio < 0.78:
        return "Sedang"

    else:
        return "Tinggi"


df[TARGET] = df["rasio_okupansi"].apply(
    kategori_penggunaan
)

print("\n[INFO] Kategori penggunaan berhasil dibuat.")

print("\nDistribusi kategori:")
print(
    df[TARGET]
    .value_counts()
    .reindex(["Rendah", "Sedang", "Tinggi"], fill_value=0)
)

# Simpan dataset hasil pemrosesan
df.to_csv(
    os.path.join(OUTPUT_DIR, "dataset_bersih.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================

print("\n[INFO] Membuat visualisasi EDA...")


# Grafik 1: Distribusi kategori
plt.figure(figsize=(8, 5))

df[TARGET].value_counts().reindex(
    ["Rendah", "Sedang", "Tinggi"],
    fill_value=0
).plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Distribusi Tingkat Penggunaan Ruang")
plt.xlabel("Kategori Penggunaan")
plt.ylabel("Jumlah Data")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(EDA_DIR, "distribusi_penggunaan.png"),
    dpi=150
)

plt.close()


# Grafik 2: Rata-rata okupansi berdasarkan jam
plt.figure(figsize=(9, 5))

rata_okupansi = (
    df.groupby("jam_mulai")["persentase_okupansi"]
    .mean()
    .sort_index()
)

rata_okupansi.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Rata-rata Okupansi Berdasarkan Jam Mulai")
plt.xlabel("Jam Mulai")
plt.ylabel("Rata-rata Okupansi (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(EDA_DIR, "okupansi_per_jam.png"),
    dpi=150
)

plt.close()


# Grafik 3: Hubungan hari dan jam
pivot = df.pivot_table(
    index="hari",
    columns="jam_mulai",
    values="persentase_okupansi",
    aggfunc="mean"
)

urutan_hari = [
    "Senin", "Selasa", "Rabu", "Kamis", "Jumat"
]

pivot = pivot.reindex(urutan_hari)

plt.figure(figsize=(10, 5))

plt.imshow(
    pivot,
    aspect="auto",
    cmap="YlGnBu"
)

plt.colorbar(
    label="Okupansi (%)"
)

plt.title("Peta Panas Okupansi Berdasarkan Hari dan Jam")
plt.xlabel("Jam Mulai")
plt.ylabel("Hari")

plt.xticks(
    range(len(pivot.columns)),
    pivot.columns
)

plt.yticks(
    range(len(pivot.index)),
    pivot.index
)

plt.tight_layout()

plt.savefig(
    os.path.join(EDA_DIR, "heatmap_hari_jam.png"),
    dpi=150
)

plt.close()

print("[OK] Tiga grafik EDA berhasil dibuat.")


# =====================================================
# 6. MENYIAPKAN FITUR DAN TARGET
# =====================================================

X = df[FEATURES].copy()
y = df[TARGET].copy()

class_counts = y.value_counts()

if len(class_counts) < 2 or class_counts.min() < 2:
    raise ValueError(
        "Setiap kategori harus memiliki minimal 2 data. "
        "Periksa distribusi kategori pada dataset."
    )

print("\n[INFO] Fitur yang digunakan:")
for fitur in FEATURES:
    print("-", fitur)

print(
    "\n[INFO] Kolom jumlah_peserta hanya digunakan "
    "untuk menghitung label, bukan sebagai fitur prediksi."
)


# =====================================================
# 7. MEMBAGI DATA TRAINING DAN TESTING
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n[INFO] Pembagian dataset:")
print("Data training:", len(X_train))
print("Data testing:", len(X_test))


# =====================================================
# 8. PREPROCESSING
# =====================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_transformer,
            CATEGORICAL_FEATURES
        )
    ]
)


# =====================================================
# 9. MEMBANGUN MODEL
# =====================================================

models = {

    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
}


# =====================================================
# 10. MELATIH DAN MENGEVALUASI MODEL
# =====================================================

hasil_evaluasi = []
trained_models = {}

print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL")
print("=" * 60)

for nama, estimator in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator)
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    prediksi = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediksi
    )

    macro_f1 = f1_score(
        y_test,
        prediksi,
        average="macro",
        zero_division=0
    )

    hasil_evaluasi.append({
        "Model": nama,
        "Accuracy": round(float(accuracy), 4),
        "Macro F1": round(float(macro_f1), 4)
    })

    trained_models[nama] = pipeline

    print(f"\n{nama}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")


# =====================================================
# 11. MEMILIH MODEL TERBAIK
# =====================================================

hasil_df = pd.DataFrame(hasil_evaluasi)

hasil_df = hasil_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\nTabel perbandingan model:")
print(
    hasil_df.to_string(index=False)
)

# Baseline tidak boleh menjadi model utama
hasil_model = hasil_df[
    hasil_df["Model"] != "Baseline"
]

model_utama = hasil_model.iloc[0]["Model"]

model_terpilih = trained_models[model_utama]

print("\n" + "=" * 60)
print("MODEL TERPILIH:", model_utama)
print("=" * 60)


# =====================================================
# 12. EVALUASI DETAIL MODEL TERPILIH
# =====================================================

prediksi_final = model_terpilih.predict(X_test)

report = classification_report(
    y_test,
    prediksi_final,
    zero_division=0
)

print("\nClassification Report:")
print(report)


# Confusion Matrix
labels = [
    "Rendah",
    "Sedang",
    "Tinggi"
]

cm = confusion_matrix(
    y_test,
    prediksi_final,
    labels=labels
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title(
    "Confusion Matrix - " + model_utama
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=150
)

plt.close()


# =====================================================
# 13. MENYIMPAN MODEL
# =====================================================

bundle = {
    "model": model_terpilih,
    "model_name": model_utama,
    "features": FEATURES,
    "target": TARGET,
    "is_demo_data": True
}

joblib.dump(
    bundle,
    MODEL_PATH
)

print("\n[OK] Model berhasil disimpan:", MODEL_PATH)


# =====================================================
# 14. MENYIMPAN HASIL EVALUASI
# =====================================================

evaluasi_json = {
    "jumlah_data": int(len(df)),
    "data_training": int(len(X_train)),
    "data_testing": int(len(X_test)),
    "model_terpilih": model_utama,
    "is_demo_data": True,

    "distribusi_kategori": {
        str(k): int(v)
        for k, v in df[TARGET].value_counts().items()
    },

    "hasil_perbandingan": hasil_evaluasi,

    "classification_report": classification_report(
        y_test,
        prediksi_final,
        output_dict=True,
        zero_division=0
    )
}

with open(
    os.path.join(OUTPUT_DIR, "evaluasi.json"),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluasi_json,
        file,
        indent=4,
        ensure_ascii=False
    )


# =====================================================
# 15. RINGKASAN
# =====================================================

print("\n" + "=" * 60)
print("PELATIHAN SELESAI")
print("=" * 60)

print("Jumlah data       :", len(df))
print("Jumlah fitur      :", len(FEATURES))
print("Model terpilih    :", model_utama)

print("\nFile yang dihasilkan:")
print("- model_okupansi.joblib")
print("- outputs/dataset_bersih.csv")
print("- outputs/evaluasi.json")
print("- outputs/confusion_matrix.png")
print("- outputs/eda/distribusi_penggunaan.png")
print("- outputs/eda/okupansi_per_jam.png")
print("- outputs/eda/heatmap_hari_jam.png")

print("\nCATATAN:")
print("Dataset masih merupakan data simulasi.")
print("Hasil evaluasi belum menggambarkan kondisi kampus nyata.")

print("\nSelesai!")
