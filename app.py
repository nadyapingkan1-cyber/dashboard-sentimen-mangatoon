import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import shap
from scipy.sparse import load_npz

# =====================================================
# 1. KONFIGURASI DASHBOARD
# =====================================================

st.set_page_config(
    page_title="MangaToon Analytics",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Mencari file CSV secara otomatis
POSSIBLE_FILES = [
    BASE_DIR / "dataset_mangatoon_hasil_pelabelan.csv",
    BASE_DIR / "data" / "dataset_mangatoon_hasil_pelabelan.csv",
]

DATA_PATH = next(
    (p for p in POSSIBLE_FILES if p.exists()),
    None
)

DATA_PATH = next((p for p in POSSIBLE_FILES if p.exists()), None)

# =====================================================
# 2. DESAIN CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #f4f6fb;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #1e293b 100%);
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 8px 5px;
    font-weight: 500;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #172554;
    margin-bottom: 4px;
}

.sub-title {
    color: #64748b;
    font-size: 14px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e5eaf2;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
    min-height: 125px;
}

.metric-label {
    font-size: 13px;
    color: #64748b;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    font-weight: 800;
    color: #172554;
    margin-top: 8px;
}

.metric-note {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 4px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #172554;
    margin-top: 15px;
    margin-bottom: 12px;
}

.info-card {
    background: white;
    border: 1px solid #e5eaf2;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
}

.stButton button {
    border-radius: 9px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMBACA DATA
# =====================================================

@st.cache_data
def load_data(path):
    data = pd.read_csv(
        path,
        sep=";",
        encoding="utf-8-sig"
    )

    # Membersihkan nama kolom
    data.columns = data.columns.str.strip()

    # Menyamakan format label sentimen
    if "Sentimen" in data.columns:
        data["Sentimen"] = (
            data["Sentimen"]
            .astype(str)
            .str.strip()
            .str.capitalize()
        )

    # Mengubah tanggal
    if "at" in data.columns:
        data["at"] = pd.to_datetime(
            data["at"],
            errors="coerce"
        )

    return data


if DATA_PATH is None:
    st.error(
        "File dataset tidak ditemukan. Letakkan "
        "'dataset_mangatoon_hasil_pelabelan.csv' "
        "di folder proyek atau di dalam folder data."
    )
    st.info(f"Folder proyek yang sedang diperiksa: {BASE_DIR}")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

if "Sentimen" not in df.columns:
    st.error("Kolom 'Sentimen' tidak ditemukan. Periksa isi file CSV.")
    st.stop()

# =====================================================
# 4. WARNA DAN PERHITUNGAN
# =====================================================

COLORS = {
    "Negatif": "#ef4444",
    "Netral": "#22c55e",
    "Positif": "#eab308"
}

ORDER = ["Negatif", "Netral", "Positif"]

jumlah = df["Sentimen"].value_counts()

negatif = int(jumlah.get("Negatif", 0))
netral = int(jumlah.get("Netral", 0))
positif = int(jumlah.get("Positif", 0))
total = len(df)

distribusi = pd.DataFrame({
    "Sentimen": ORDER,
    "Jumlah": [negatif, netral, positif]
})

distribusi["Persentase"] = (
    distribusi["Jumlah"] / total * 100
    if total > 0 else 0
)

# =====================================================
# 5. SIDEBAR NAVIGASI
# =====================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 5px 25px 5px;">
        <div style="font-size:34px;">📚</div>
        <div style="font-size:21px;font-weight:800;">
            MangaToon
        </div>
        <div style="font-size:12px;color:#94a3b8;">
            SENTIMENT ANALYTICS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    menu = st.radio(
        "NAVIGASI",
        [
            "Overview",
            "Dataset Ulasan",
            "Distribusi Sentimen",
            "Tren Sentimen",
            "Perbandingan Balancing",
            "Evaluasi Model",
            "Optimasi Optuna",
            "Interpretasi SHAP"
        ],
        label_visibility="visible"
    )

    st.markdown("---")
    st.caption("INFORMASI DATA")
    st.write(f"Total data: **{total:,}**")
    st.write("Sumber: Google Play Store")
    st.write("Aplikasi: MangaToon")
# =====================================================
# 6. HEADER
# =====================================================

def header(judul, deskripsi):
    st.markdown(
        f'<div class="main-title">{judul}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="sub-title">{deskripsi}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 7. HALAMAN OVERVIEW
# =====================================================

if menu == "Overview":

    header(
        "Dashboard Overview",
        "Ringkasan hasil analisis sentimen ulasan pengguna aplikasi MangaToon."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL ULASAN", f"{total:,}", "Seluruh data penelitian")

    with c2:
        metric_card("SENTIMEN POSITIF", f"{positif:,}",
                    f"{positif / total * 100:.2f}% dari data" if total else "0%")

    with c3:
        metric_card("SENTIMEN NETRAL", f"{netral:,}",
                    f"{netral / total * 100:.2f}% dari data" if total else "0%")

    with c4:
        metric_card("SENTIMEN NEGATIF", f"{negatif:,}",
                    f"{negatif / total * 100:.2f}% dari data" if total else "0%")

    st.markdown('<div class="section-title">Ringkasan Distribusi Sentimen</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 1])

    with col1:
        fig = px.pie(
            distribusi,
            names="Sentimen",
            values="Jumlah",
            hole=0.62,
            color="Sentimen",
            color_discrete_map=COLORS
        )

        fig.update_traces(
            textinfo="percent+label",
            textfont_size=13
        )

        fig.update_layout(
            height=370,
            margin=dict(t=20, b=20, l=10, r=10),
            legend_title_text="Sentimen"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Persentase Setiap Kelas")

        for _, row in distribusi.iterrows():
            st.write(
                f"**{row['Sentimen']}** — "
                f"{row['Jumlah']:,} ulasan "
                f"({row['Persentase']:.2f}%)"
            )

            st.progress(
                min(float(row["Persentase"]) / 100, 1.0)
            )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <b>Informasi Penelitian</b>
            <p style="color:#64748b;font-size:13px;">
            Dataset berasal dari komentar pengguna aplikasi MangaToon
            di Google Play Store. Label sentimen pada dataset utama
            diperoleh melalui proses pelabelan otomatis berbasis
            data referensi yang telah divalidasi ahli.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Perbandingan Akurasi Model</div>',
                unsafe_allow_html=True)

    hasil_model = pd.DataFrame({
        "Model": ["Complement Naive Bayes", "SVM"],
        "Akurasi": [84.70, 87.66]
    })

    fig = px.bar(
        hasil_model,
        x="Model",
        y="Akurasi",
        color="Model",
        text="Akurasi",
        color_discrete_sequence=["#64748b", "#2563eb"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Akurasi (%)",
        xaxis_title="",
        yaxis_range=[0, 100],
        showlegend=False,
        height=350
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Complement Naive Bayes menggunakan skenario tanpa balancing, "
        "sedangkan SVM menggunakan skenario SMOTE."
    )


# =====================================================
# 8. HALAMAN DATASET ULASAN
# =====================================================

elif menu == "Dataset Ulasan":

    header(
        "Dataset Ulasan",
        "Menampilkan data komentar pengguna MangaToon beserta hasil pelabelan sentimen."
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        kata_kunci = st.text_input(
            "Cari komentar",
            placeholder="Masukkan kata yang ingin dicari..."
        )

    with col2:
        filter_sentimen = st.selectbox(
            "Filter Sentimen",
            ["Semua"] + ORDER
        )

    data_tampil = df.copy()

    if filter_sentimen != "Semua":
        data_tampil = data_tampil[
            data_tampil["Sentimen"] == filter_sentimen
        ]

    if kata_kunci:
        kolom_cari = [
            c for c in ["content", "hasil_preprocessing"]
            if c in data_tampil.columns
        ]

        if kolom_cari:
            mask = False

            for kolom in kolom_cari:
                mask = mask | data_tampil[kolom].astype(str).str.contains(
                    kata_kunci,
                    case=False,
                    na=False
                )

            data_tampil = data_tampil[mask]

    st.write(f"**Jumlah data ditampilkan: {len(data_tampil):,}**")

    kolom_prioritas = [
        "userName",
        "score",
        "at",
        "content",
        "hasil_preprocessing",
        "Sentimen"
    ]

    kolom_tersedia = [
        c for c in kolom_prioritas if c in data_tampil.columns
    ]

    st.dataframe(
        data_tampil[kolom_tersedia],
        use_container_width=True,
        hide_index=True
    )

    csv = data_tampil.to_csv(
        index=False,
        sep=";"
    ).encode("utf-8-sig")

    st.download_button(
        "⬇️ Download Data yang Ditampilkan",
        data=csv,
        file_name="data_ulasan_mangatoon.csv",
        mime="text/csv"
    )


# =====================================================
# 9. HALAMAN DISTRIBUSI SENTIMEN
# =====================================================

elif menu == "Distribusi Sentimen":

    header(
        "Distribusi Sentimen",
        "Analisis jumlah dan persentase komentar berdasarkan kelas sentimen."
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            distribusi,
            x="Sentimen",
            y="Jumlah",
            color="Sentimen",
            text="Jumlah",
            color_discrete_map=COLORS,
            category_orders={"Sentimen": ORDER}
        )

        fig.update_traces(textposition="outside")
        fig.update_layout(
            title="Jumlah Ulasan per Sentimen",
            yaxis_title="Jumlah Ulasan",
            xaxis_title="",
            showlegend=False,
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.pie(
            distribusi,
            names="Sentimen",
            values="Jumlah",
            hole=0.5,
            color="Sentimen",
            color_discrete_map=COLORS
        )

        fig.update_traces(textinfo="label+percent")
        fig.update_layout(
            title="Persentase Sentimen",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Tabel Distribusi Sentimen")

    tabel = distribusi.copy()
    tabel["Persentase"] = tabel["Persentase"].map(
        lambda x: f"{x:.2f}%"
    )

    st.dataframe(
        tabel,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 10. HALAMAN TREN SENTIMEN
# =====================================================

elif menu == "Tren Sentimen":

    header(
        "Tren Sentimen",
        "Perkembangan jumlah komentar positif, netral, dan negatif berdasarkan waktu."
    )

    if "at" not in df.columns:
        st.warning("Kolom tanggal 'at' tidak tersedia pada dataset.")

    else:
        data_tren = df.dropna(subset=["at"]).copy()

        if data_tren.empty:
            st.warning("Tidak ada tanggal yang valid untuk ditampilkan.")

        else:
            data_tren["Bulan"] = (
                data_tren["at"].dt.to_period("M").astype(str)
            )

            tren = (
                data_tren.groupby(["Bulan", "Sentimen"])
                .size()
                .reset_index(name="Jumlah")
            )

            fig = px.line(
                tren,
                x="Bulan",
                y="Jumlah",
                color="Sentimen",
                markers=True,
                color_discrete_map=COLORS,
                category_orders={"Sentimen": ORDER}
            )

            fig.update_layout(
                title="Tren Sentimen Bulanan",
                xaxis_title="Bulan",
                yaxis_title="Jumlah Ulasan",
                height=480,
                hovermode="x unified"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Data Tren Bulanan")

            tabel_tren = tren.pivot(
                index="Bulan",
                columns="Sentimen",
                values="Jumlah"
            ).fillna(0).reset_index()

            st.dataframe(
                tabel_tren,
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 11. HALAMAN PERBANDINGAN BALANCING
# =====================================================

elif menu == "Perbandingan Balancing":

    header(
        "Perbandingan Metode Balancing",
        "Perbandingan hasil pengujian model pada empat skenario penanganan ketidakseimbangan kelas."
    )

    st.markdown("### Complement Naive Bayes")

    nb = pd.DataFrame({
        "Metode": [
            "Tanpa Balancing",
            "Random Oversampling",
            "Random Undersampling",
            "SMOTE"
        ],
        "Jumlah Data Latih": [5800, 8187, 3849, 8187],
        "Accuracy": [84.70, 83.53, 83.67, 84.08],
        "Precision Macro": [83.57, 81.82, 81.95, 82.50],
        "Recall Macro": [82.42, 82.38, 83.19, 82.91],
        "F1-Score Macro": [82.83, 82.08, 82.47, 82.69]
    })

    st.dataframe(
        nb.style.format({
            "Accuracy": "{:.2f}%",
            "Precision Macro": "{:.2f}%",
            "Recall Macro": "{:.2f}%",
            "F1-Score Macro": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Support Vector Machine (SVM)")

    svm = pd.DataFrame({
        "Metode": [
            "Tanpa Balancing",
            "Random Oversampling",
            "Random Undersampling",
            "SMOTE"
        ],
        "Accuracy": [87.46, 87.46, 84.98, 87.66],
        "Precision Macro": [86.69, 86.23, 83.61, 86.57],
        "Recall Macro": [85.92, 86.54, 85.29, 86.62],
        "F1-Score Macro": [86.28, 86.36, 84.08, 86.57]
    })

    st.dataframe(
        svm.style.format({
            "Accuracy": "{:.2f}%",
            "Precision Macro": "{:.2f}%",
            "Recall Macro": "{:.2f}%",
            "F1-Score Macro": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Grafik Perbandingan Akurasi")

    gabungan = pd.concat([
        nb[["Metode", "Accuracy"]].assign(Model="Complement Naive Bayes"),
        svm[["Metode", "Accuracy"]].assign(Model="SVM")
    ])

    fig = px.bar(
        gabungan,
        x="Metode",
        y="Accuracy",
        color="Model",
        barmode="group",
        text="Accuracy",
        color_discrete_sequence=["#64748b", "#2563eb"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Accuracy (%)",
        xaxis_title="Metode Balancing",
        yaxis_range=[0, 100],
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Perbandingan Model Terbaik")

    terbaik = pd.DataFrame({
        "Metrik": [
            "Accuracy",
            "Precision Macro",
            "Recall Macro",
            "F1-Score Macro"
        ],
        "Complement Naive Bayes": [
            84.70, 83.57, 82.42, 82.83
        ],
        "SVM": [
            87.66, 86.57, 86.62, 86.57
        ]
    })

    st.dataframe(
        terbaik.style.format({
            "Complement Naive Bayes": "{:.2f}%",
            "SVM": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Berdasarkan hasil eksperimen yang dimasukkan, "
        "SVM dengan SMOTE memperoleh Accuracy dan F1-Score Macro "
        "tertinggi dibandingkan skenario lainnya."
    )


# =====================================================
# 12. HALAMAN EVALUASI MODEL
# =====================================================
elif menu == "Evaluasi Model":

    header(
        "Evaluasi Model",
        "Hasil evaluasi performa model klasifikasi sentimen."
    )

    pilihan = st.selectbox(
        "Pilih Model",
        [
            "Complement Naive Bayes - Tanpa Balancing",
            "SVM - SMOTE"
        ]
    )

    if pilihan == "Complement Naive Bayes - Tanpa Balancing":

        metrik = {
            "Accuracy": 84.70,
            "Precision Macro": 83.57,
            "Recall Macro": 82.42,
            "F1-Score Macro": 82.83
        }

        cm = [
            [608, 41, 34],
            [59, 220, 42],
            [30, 16, 401]
        ]

        laporan = pd.DataFrame({
            "Sentimen": ["Negatif", "Netral", "Positif"],
            "Precision": [0.8723, 0.7942]
