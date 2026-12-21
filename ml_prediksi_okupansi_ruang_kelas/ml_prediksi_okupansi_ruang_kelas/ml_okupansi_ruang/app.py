
import os
import joblib
import pandas as pd
import streamlit as st


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Prediksi Okupansi Ruang Kelas",
    page_icon="🏫",
    layout="centered"
)

MODEL_PATH = "model_okupansi.joblib"


# =====================================================
# 2. DESAIN APLIKASI (CUSTOM CSS)
# =====================================================

st.markdown("""
<style>

/* Latar dan lebar halaman */
.stApp {
    background-color: #f4f7fb;
}

.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Judul */
h1 {
    color: #16324f !important;
    font-size: 2.15rem !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #16324f !important;
    font-weight: 700 !important;
}

/* Header */
.header-box {
    background: linear-gradient(135deg, #16324f, #087e8b);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 5px 15px rgba(22, 50, 79, 0.12);
}

.header-box h2 {
    color: white !important;
    margin-bottom: 10px;
    font-size: 25px;
}

.header-box p {
    color: #e7f5f7;
    font-size: 15px;
    margin-bottom: 0;
}

/* Form */
[data-testid="stForm"] {
    background: white;
    border: 1px solid #dce5ee;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 14px rgba(22, 50, 79, 0.05);
}

/* Label input */
[data-testid="stWidgetLabel"] p {
    color: #263f57;
    font-weight: 600;
}

/* Input */
div[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: #d5e0eb;
}

/* Tombol utama */
div.stFormSubmitButton > button {
    background: linear-gradient(135deg, #087e8b, #10a6a0);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    font-size: 15px;
    transition: all 0.2s ease;
}

div.stFormSubmitButton > button:hover {
    background: linear-gradient(135deg, #06636e, #078b86);
    color: white;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 5px 12px rgba(8, 126, 139, 0.2);
}

/* Tombol lainnya */
.stButton > button {
    border-radius: 9px;
}

/* Kotak informasi */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Tabel */
[data-testid="stDataFrame"] {
    border: 1px solid #dce5ee;
    border-radius: 12px;
    overflow: hidden;
}

/* Garis pembatas */
hr {
    border-color: #dce5ee;
    margin-top: 1.8rem;
    margin-bottom: 1.8rem;
}

/* Footer */
.footer-text {
    text-align: center;
    color: #8292a5;
    font-size: 12px;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL MACHINE LEARNING
# =====================================================

if not os.path.exists(MODEL_PATH):
    st.error(
        "File model belum ditemukan. "
        "Jalankan python train_model.py terlebih dahulu."
    )
    st.stop()

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
model_name = bundle["model_name"]
is_demo = bundle.get("is_demo_data", False)


# =====================================================
# 4. HEADER APLIKASI
# =====================================================

st.markdown("""
<div class="header-box">
    <h2>🏫 Prediksi Penggunaan Ruang Kelas</h2>
    <p>
        Sistem Machine Learning untuk memperkirakan tingkat penggunaan
        ruang kelas kampus dan memberikan rekomendasi alternatif jadwal.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(f"🤖 Model Machine Learning aktif: **{model_name}**")

if is_demo:
    st.warning(
        "⚠️ Aplikasi saat ini menggunakan DATA SIMULASI. "
        "Hasil prediksi hanya untuk demonstrasi dan belum tervalidasi "
        "menggunakan data penggunaan ruang kelas kampus sebenarnya."
    )

st.divider()


# =====================================================
# 5. FORM INPUT PENGGUNAAN RUANG
# =====================================================

st.subheader("📝 Masukkan Rencana Penggunaan Ruang")

st.write(
    "Silakan lengkapi informasi berikut untuk mengetahui "
    "perkiraan tingkat penggunaan ruang kelas."
)

with st.form("form_prediksi"):

    col1, col2 = st.columns(2)

    with col1:

        hari = st.selectbox(
            "📅 Hari",
            ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
        )

        jam_mulai = st.selectbox(
            "🕒 Jam Mulai",
            [7, 8, 9, 10, 11, 13, 14, 15, 16],
            index=1,
            format_func=lambda x: f"{x:02d}.00"
        )

        durasi_jam = st.selectbox(
            "⏱️ Durasi Kegiatan",
            [1, 2, 3],
            index=1,
            format_func=lambda x: f"{x} jam"
        )

    with col2:

        kapasitas_ruang = st.selectbox(
            "👥 Kapasitas Ruang",
            [30, 40, 50, 60, 80, 120],
            index=2,
            format_func=lambda x: f"{x} orang"
        )

        jenis_kegiatan = st.selectbox(
            "📚 Jenis Kegiatan",
            [
                "Kuliah Teori",
                "Praktikum",
                "Seminar",
                "Rapat UKM",
                "Ujian"
            ]
        )

    submitted = st.form_submit_button(
        "🔍 Analisis Penggunaan Ruang",
        use_container_width=True
    )


# =====================================================
# 6. PROSES PREDIKSI
# =====================================================

if submitted:

    row = pd.DataFrame([{
        "hari": hari,
        "jam_mulai": jam_mulai,
        "durasi_jam": durasi_jam,
        "kapasitas_ruang": kapasitas_ruang,
        "jenis_kegiatan": jenis_kegiatan
    }])

    pred = model.predict(row)[0]

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    if pred == "Tinggi":

        st.error(
            f"### Tingkat Penggunaan: {pred}\n\n"
            "Jadwal ini diperkirakan memiliki tingkat penggunaan tinggi."
        )

    elif pred == "Sedang":

        st.warning(
            f"### Tingkat Penggunaan: {pred}\n\n"
            "Jadwal ini diperkirakan memiliki tingkat penggunaan sedang."
        )

    else:

        st.success(
            f"### Tingkat Penggunaan: {pred}\n\n"
            "Jadwal ini diperkirakan memiliki tingkat penggunaan rendah."
        )


    # =================================================
    # 7. ALASAN HASIL PREDIKSI
    # =================================================

    st.subheader("💡 Alasan Hasil Prediksi")

    alasan = []

    if hari in ["Senin", "Selasa", "Rabu"]:
        alasan.append(
            "Hari berada pada awal hingga pertengahan minggu."
        )

    if 8 <= jam_mulai <= 11:
        alasan.append(
            "Waktu penggunaan berada pada rentang pagi."
        )

    elif jam_mulai >= 13:
        alasan.append(
            "Waktu penggunaan berada pada rentang siang hingga sore."
        )

    if durasi_jam >= 3:
        alasan.append(
            "Durasi kegiatan relatif panjang."
        )

    if jenis_kegiatan in ["Ujian", "Seminar"]:
        alasan.append(
            f"Jenis kegiatan berupa {jenis_kegiatan}."
        )

    elif jenis_kegiatan == "Praktikum":
        alasan.append(
            "Kegiatan praktikum dapat memerlukan fasilitas ruang khusus."
        )

    if not alasan:
        alasan.append(
            "Prediksi diperoleh dari pola yang dipelajari model "
            "berdasarkan kombinasi seluruh fitur input."
        )

    for item in alasan:
        st.markdown(f"- {item}")

    st.caption(
        "Catatan: alasan di atas merupakan penjelasan berdasarkan "
        "karakteristik input, bukan penjelasan kausal atau fitur "
        "terpenting yang dihitung langsung oleh model."
    )


    # =================================================
    # 8. REKOMENDASI SLOT DAN RUANG ALTERNATIF
    # =================================================

    st.divider()
    st.subheader("🎯 Rekomendasi Slot dan Ruang Alternatif")

    st.write(
        "Sistem mencoba beberapa kombinasi hari, jam, dan kapasitas "
        "ruang menggunakan model Machine Learning untuk mencari "
        "alternatif dengan kategori penggunaan yang lebih rendah."
    )

    daftar_hari = [
        "Senin", "Selasa", "Rabu", "Kamis", "Jumat"
    ]

    daftar_jam = [
        7, 8, 9, 10, 11, 13, 14, 15, 16
    ]

    daftar_kapasitas = [
        30, 40, 50, 60, 80, 120
    ]

    urutan_status = {
        "Rendah": 0,
        "Sedang": 1,
        "Tinggi": 2
    }

    alternatif = []

    for hari_alt in daftar_hari:

        for jam_alt in daftar_jam:

            for kapasitas_alt in daftar_kapasitas:

                if (
                    hari_alt == hari
                    and jam_alt == jam_mulai
                    and kapasitas_alt == kapasitas_ruang
                ):
                    continue

                data_alternatif = pd.DataFrame([{
                    "hari": hari_alt,
                    "jam_mulai": jam_alt,
                    "durasi_jam": durasi_jam,
                    "kapasitas_ruang": kapasitas_alt,
                    "jenis_kegiatan": jenis_kegiatan
                }])

                pred_alternatif = model.predict(
                    data_alternatif
                )[0]

                if (
                    urutan_status[pred_alternatif]
                    < urutan_status[pred]
                ):

                    alternatif.append({
                        "Hari": hari_alt,
                        "Jam Mulai": f"{jam_alt:02d}.00",
                        "Kapasitas Ruang": f"{kapasitas_alt} orang",
                        "Prediksi": pred_alternatif,
                        "peringkat": urutan_status[pred_alternatif]
                    })

    alternatif = sorted(
        alternatif,
        key=lambda x: (
            x["peringkat"],
            daftar_hari.index(x["Hari"]),
            int(x["Jam Mulai"].split(".")[0]),
            int(x["Kapasitas Ruang"].split()[0])
        )
    )

    if alternatif:

        st.success(
            f"Berhasil! Ditemukan {len(alternatif)} kombinasi "
            "alternatif dengan kategori prediksi lebih rendah."
        )

        st.write(
            "**Tiga rekomendasi terbaik berdasarkan hasil prediksi:**"
        )

        hasil_alternatif = []

        for item in alternatif[:3]:

            hasil_alternatif.append({
                "Hari": item["Hari"],
                "Jam": item["Jam Mulai"],
                "Kapasitas": item["Kapasitas Ruang"],
                "Prediksi Penggunaan": item["Prediksi"]
            })

        st.dataframe(
            pd.DataFrame(hasil_alternatif),
            hide_index=True,
            use_container_width=True
        )

    else:

        st.warning(
            "Belum ditemukan kombinasi alternatif dengan kategori "
            "prediksi lebih rendah. Pertimbangkan untuk mempertahankan "
            "jadwal atau mengevaluasi kembali pilihan ruang."
        )

    st.caption(
        "Catatan: rekomendasi merupakan hasil simulasi prediksi model. "
        "Sistem belum memeriksa jadwal kosong atau ketersediaan ruang "
        "secara nyata."
    )


    # =================================================
    # 9. PROBABILITAS PREDIKSI
    # =================================================

    if hasattr(model, "predict_proba"):

        st.divider()
        st.subheader("📈 Probabilitas Prediksi Model")

        probs = model.predict_proba(row)[0]
        classes = model.classes_

        probability_df = pd.DataFrame({
            "Kategori": classes,
            "Probabilitas": probs
        })

        probability_df["Probabilitas (%)"] = (
            probability_df["Probabilitas"] * 100
        ).round(2)

        st.bar_chart(
            probability_df.set_index("Kategori")["Probabilitas (%)"]
        )

        st.dataframe(
            probability_df[["Kategori", "Probabilitas (%)"]],
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Probabilitas merupakan keluaran model, bukan jaminan "
            "bahwa kondisi aktual akan sesuai dengan prediksi."
        )


    # =================================================
    # 10. RINGKASAN RENCANA PENGGUNAAN
    # =================================================

    st.divider()
    st.subheader("📋 Ringkasan Rencana Penggunaan")

    ringkasan = pd.DataFrame({
        "Informasi": [
            "Hari",
            "Jam Mulai",
            "Durasi",
            "Kapasitas Ruang",
            "Jenis Kegiatan",
            "Hasil Prediksi"
        ],

        "Keterangan": [
            hari,
            f"{jam_mulai:02d}.00",
            f"{durasi_jam} jam",
            f"{kapasitas_ruang} orang",
            jenis_kegiatan,
            pred
        ]
    })

    st.dataframe(
        ringkasan,
        hide_index=True,
        use_container_width=True
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer-text">
    <b>Kelompok 12 - Teknik Informatika Universitas Bengkulu</b>
    <br>
    Prototipe Machine Learning Prediksi Penggunaan Ruang Kelas Kampus
</div>
""", unsafe_allow_html=True)
