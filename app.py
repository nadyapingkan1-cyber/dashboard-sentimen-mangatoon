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
            "Precision": [0.8723, 0.7942, 0.8407],
            "Recall": [0.8902, 0.6854, 0.8971],
            "F1-Score": [0.8812, 0.7358, 0.8680],
            "Support": [683, 321, 447]
        })

        judul_cm = "Confusion Matrix Complement Naive Bayes"

    else:

        metrik = {
            "Accuracy": 87.66,
            "Precision Macro": 86.57,
            "Recall Macro": 86.62,
            "F1-Score Macro": 86.57
        }

        cm = [
            [623, 39, 21],
            [29, 267, 25],
            [38, 27, 382]
        ]

        laporan = pd.DataFrame({
            "Sentimen": ["Negatif", "Netral", "Positif"],
            "Precision": [0.9029, 0.8018, 0.8925],
            "Recall": [0.9122, 0.8318, 0.8546],
            "F1-Score": [0.9075, 0.8165, 0.8731],
            "Support": [683, 321, 447]
        })

        judul_cm = "Confusion Matrix SVM + SMOTE"

    # KARTU METRIK
    c1, c2, c3, c4 = st.columns(4)

    for col, (nama, nilai) in zip(
        [c1, c2, c3, c4],
        metrik.items()
    ):
        with col:
            metric_card(
                nama.upper(),
                f"{nilai:.2f}%",
                "Hasil evaluasi model"
            )

    # GRAFIK METRIK
    st.markdown("### Grafik Metrik Evaluasi")

    metrik_df = pd.DataFrame({
        "Metrik": list(metrik.keys()),
        "Nilai": list(metrik.values())
    })

    fig = px.bar(
        metrik_df,
        x="Metrik",
        y="Nilai",
        color="Metrik",
        text="Nilai",
        color_discrete_sequence=[
            "#2563eb",
            "#0d9488",
            "#eab308",
            "#8b5cf6"
        ]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Nilai (%)",
        yaxis_range=[0, 100],
        showlegend=False,
        height=380
    )

    st.plotly_chart(fig, use_container_width=True)

    # CONFUSION MATRIX
    st.markdown("### Confusion Matrix")

    labels = ["Negatif", "Netral", "Positif"]

    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        x=labels,
        y=labels,
        labels={
            "x": "Prediksi",
            "y": "Aktual",
            "color": "Jumlah"
        }
    )

    fig.update_layout(
        title=judul_cm,
        height=430
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Baris menunjukkan kelas aktual, sedangkan kolom "
        "menunjukkan kelas hasil prediksi."
    )

    # CLASSIFICATION REPORT
    st.markdown("### Classification Report")

    st.dataframe(
        laporan.style.format({
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Interpretasi Hasil")

    if pilihan == "SVM - SMOTE":

        st.info(
            "Model SVM dengan SMOTE memperoleh akurasi sebesar "
            "87,66%. Kelas Negatif memiliki F1-Score sebesar "
            "0,9075, kelas Netral sebesar 0,8165, dan kelas "
            "Positif sebesar 0,8731."
        )

    else:

        st.info(
            "Model Complement Naive Bayes tanpa balancing "
            "memperoleh akurasi sebesar 84,70%. Kelas Negatif "
            "memiliki F1-Score sebesar 0,8812, kelas Netral "
            "sebesar 0,7358, dan kelas Positif sebesar 0,8680."
        )
# =====================================================
# 13. HALAMAN OPTIMASI OPTUNA
# =====================================================

elif menu == "Optimasi Optuna":

    header(
        "Optimasi Hyperparameter Optuna",
        "Perbandingan hasil optimasi parameter algoritma SVM dan Complement Naive Bayes."
    )

    hasil_optuna = pd.DataFrame([
        {
            "Algoritma": "SVM",
            "Metode Balancing": "SMOTE",
            "Parameter Terbaik": "C = 0.9847",
            "Macro F1 CV": 0.8425,
            "Accuracy": 87.66,
            "Precision Macro": 86.57,
            "Recall Macro": 86.62,
            "F1-Score Macro": 86.57
        },
        {
            "Algoritma": "SVM",
            "Metode Balancing": "Tanpa Balancing",
            "Parameter Terbaik": "C = 0.6905",
            "Macro F1 CV": 0.8399,
            "Accuracy": 87.32,
            "Precision Macro": 86.48,
            "Recall Macro": 85.60,
            "F1-Score Macro": 86.01
        },
        {
            "Algoritma": "SVM",
            "Metode Balancing": "Random Oversampling",
            "Parameter Terbaik": "C = 0.7801",
            "Macro F1 CV": 0.8431,
            "Accuracy": 87.11,
            "Precision Macro": 85.75,
            "Recall Macro": 86.25,
            "F1-Score Macro": 85.97
        },
        {
            "Algoritma": "SVM",
            "Metode Balancing": "Random Undersampling",
            "Parameter Terbaik": "C = 1.5865",
            "Macro F1 CV": 0.8250,
            "Accuracy": 85.53,
            "Precision Macro": 84.01,
            "Recall Macro": 85.35,
            "F1-Score Macro": 84.48
        },
        {
            "Algoritma": "Complement Naive Bayes",
            "Metode Balancing": "SMOTE",
            "Parameter Terbaik": "alpha = 1.3819",
            "Macro F1 CV": 0.8268,
            "Accuracy": 85.53,
            "Precision Macro": 83.73,
            "Recall Macro": 85.04,
            "F1-Score Macro": 84.28
        },
        {
            "Algoritma": "Complement Naive Bayes",
            "Metode Balancing": "Random Undersampling",
            "Parameter Terbaik": "alpha = 2.0268",
            "Macro F1 CV": 0.8275,
            "Accuracy": 84.49,
            "Precision Macro": 82.74,
            "Recall Macro": 84.53,
            "F1-Score Macro": 83.40
        },
        {
            "Algoritma": "Complement Naive Bayes",
            "Metode Balancing": "Tanpa Balancing",
            "Parameter Terbaik": "alpha = 0.4764",
            "Macro F1 CV": 0.8175,
            "Accuracy": 85.11,
            "Precision Macro": 84.12,
            "Recall Macro": 82.87,
            "F1-Score Macro": 83.27
        },
        {
            "Algoritma": "Complement Naive Bayes",
            "Metode Balancing": "Random Oversampling",
            "Parameter Terbaik": "alpha = 2.5256",
            "Macro F1 CV": 0.8274,
            "Accuracy": 84.36,
            "Precision Macro": 82.52,
            "Recall Macro": 83.91,
            "F1-Score Macro": 83.09
        }
    ])

    # Kartu hasil terbaik
    terbaik = hasil_optuna.loc[
        hasil_optuna["F1-Score Macro"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "ALGORITMA TERBAIK",
            "SVM",
            "Support Vector Machine"
        )

    with c2:
        metric_card(
            "METODE BALANCING",
            "SMOTE",
            "Hasil pengujian terbaik"
        )

    with c3:
        metric_card(
            "MACRO F1 TESTING",
            f"{terbaik['F1-Score Macro']:.2f}%",
            "Nilai tertinggi"
        )

    st.markdown("### Tabel Hasil Optimasi Optuna")

    st.dataframe(
        hasil_optuna.style.format({
            "Macro F1 CV": "{:.4f}",
            "Accuracy": "{:.2f}%",
            "Precision Macro": "{:.2f}%",
            "Recall Macro": "{:.2f}%",
            "F1-Score Macro": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Grafik Macro F1
    st.markdown("### Perbandingan Macro F1 pada Data Testing")

    fig = px.bar(
        hasil_optuna,
        x="Metode Balancing",
        y="F1-Score Macro",
        color="Algoritma",
        barmode="group",
        text="F1-Score Macro",
        color_discrete_sequence=["#64748b", "#2563eb"],
        hover_data=["Parameter Terbaik", "Accuracy"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="F1-Score Macro (%)",
        xaxis_title="Metode Balancing",
        yaxis_range=[0, 100],
        height=480
    )

    st.plotly_chart(fig, use_container_width=True)

    # Grafik Accuracy
    st.markdown("### Perbandingan Accuracy")

    fig = px.bar(
        hasil_optuna,
        x="Metode Balancing",
        y="Accuracy",
        color="Algoritma",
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

    st.info(
        "Berdasarkan hasil optimasi dan pengujian, "
        "SVM dengan SMOTE memperoleh F1-Score Macro tertinggi "
        "sebesar 86,57% dan Accuracy sebesar 87,66%."
    )
# =====================================================
# 14. HALAMAN INTERPRETASI SHAP
# =====================================================

elif menu == "Interpretasi SHAP":

    header(
        "Interpretasi Model Menggunakan SHAP",
        "Menampilkan kontribusi fitur kata terhadap prediksi sentimen menggunakan model SVM dengan SMOTE."
    )

    # Memeriksa ketersediaan file
    file_shap = [
        ARTIFACT_DIR / "shap_values.npy",
        ARTIFACT_DIR / "X_test_tfidf_shap.npz",
        ARTIFACT_DIR / "fitur_shap.npy"
    ]

    if not all(file.exists() for file in file_shap):

        st.warning(
            "File hasil SHAP belum ditemukan. "
            "Pastikan folder artifacts sudah diletakkan "
            "di dalam folder proyek dashboard."
        )

    else:

        # Membaca hasil SHAP
        shap_data = np.load(
            ARTIFACT_DIR / "shap_values.npy"
        )

        X_shap = load_npz(
            ARTIFACT_DIR / "X_test_tfidf_shap.npz"
        )

        fitur_shap = np.load(
            ARTIFACT_DIR / "fitur_shap.npy",
            allow_pickle=True
        )

        kelas_sentimen = [
            "Negatif",
            "Netral",
            "Positif"
        ]

        st.markdown("### Informasi Model")

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "ALGORITMA",
                "SVM",
                "Linear Support Vector Machine"
            )

        with c2:
            metric_card(
                "BALANCING",
                "SMOTE",
                "Metode penyeimbangan data"
            )

        with c3:
            metric_card(
                "JUMLAH FITUR",
                f"{len(fitur_shap):,}",
                "Fitur TF-IDF"
            )

        st.markdown("### Informasi Data SHAP")

        st.write(
            f"Jumlah data yang dianalisis: **{shap_data.shape[0]:,}**"
        )

        st.write(
            f"Jumlah fitur: **{shap_data.shape[1]:,}**"
        )

        st.write(
            f"Jumlah kelas: **{shap_data.shape[2]}**"
        )

        st.markdown("---")

        st.markdown("### Visualisasi SHAP Setiap Kelas Sentimen")

        st.markdown("""
        Grafik berikut menunjukkan kontribusi fitur kata
        terhadap skor keputusan model pada masing-masing
        kelas sentimen.
        """)

        for i, kelas in enumerate(kelas_sentimen):

            with st.expander(
                f"SHAP Sentimen {kelas}",
                expanded=(i == 0)
            ):

                fig, ax = plt.subplots(figsize=(10, 6))

                shap.summary_plot(
                    shap_data[:, :, i],
                    X_shap,
                    feature_names=fitur_shap,
                    max_display=20,
                    show=False
                )

                st.pyplot(
                    plt.gcf(),
                    use_container_width=True
                )

                plt.close()

                st.caption(
                    f"Grafik menunjukkan 20 fitur teratas "
                    f"yang berkontribusi terhadap skor kelas {kelas}."
                )

        st.markdown("---")

        st.markdown("### Penjelasan Interpretasi SHAP")

        st.markdown("""
        - **Nilai SHAP positif:** fitur mendorong skor keputusan
          model ke arah kelas yang sedang dianalisis.
        - **Nilai SHAP negatif:** fitur menurunkan skor keputusan
          model untuk kelas tersebut.
        - **Warna merah:** nilai fitur TF-IDF relatif tinggi.
        - **Warna biru:** nilai fitur TF-IDF relatif rendah.

        Interpretasi nilai SHAP harus disesuaikan dengan kelas
        yang sedang ditampilkan. Nilai SHAP positif pada kelas
        Negatif, misalnya, berarti fitur tersebut mendorong
        keputusan model ke kelas Negatif, bukan Positif.
        """)

# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;font-size:12px;padding:10px;">
        MangaToon Sentiment Analysis Dashboard
        <br>
        Analisis Sentimen Komentar Pengguna Aplikasi MangaToon
        <br>
        Google Play Store
    </div>
    """,
    unsafe_allow_html=True
    )
