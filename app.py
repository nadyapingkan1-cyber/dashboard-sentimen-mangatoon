import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Dashboard Sentimen Mangatoon",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hasil evaluasi yang tercantum pada notebook analisis
SENTIMEN = pd.DataFrame({
    "Sentimen": ["Negatif", "Netral", "Positif"],
    "Jumlah": [3412, 1604, 2235],
    "Persentase": [47.06, 22.12, 30.82]
})

RATING = pd.DataFrame({
    "Rating": [1, 2, 3, 4, 5],
    "Jumlah": [2185, 704, 877, 863, 2622]
})

EVALUASI = pd.DataFrame([
    ["Complement Naive Bayes", "Tanpa Balancing", 84.70, 83.57, 82.42, 82.83],
    ["SVM", "Tanpa Balancing", 87.46, 86.69, 85.92, 86.28],
    ["SVM", "Random Oversampling", 87.46, 86.23, 86.54, 86.36],
    ["SVM", "Random Undersampling", 84.98, 83.61, 85.29, 84.08],
    ["SVM", "SMOTE", 87.66, 86.57, 86.62, 86.57],
], columns=["Model", "Balancing", "Accuracy", "Precision", "Recall", "F1-Score"])

st.sidebar.title("📊 Analisis Sentimen")
st.sidebar.caption("Ulasan pengguna aplikasi Mangatoon")
page = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Dataset & Rating", "Analisis Sentimen", "Evaluasi Model", "Interpretasi SHAP"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Dashboard dibuat berdasarkan hasil notebook analisis sentimen.")

def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)

if page == "Beranda":
    st.title("Dashboard Analisis Sentimen Mangatoon")
    st.markdown("Ringkasan hasil analisis sentimen terhadap komentar pengguna aplikasi Mangatoon.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total komentar", "7.251")
    with c2: metric_card("Sentimen negatif", "3.412", "47,06% dari seluruh komentar")
    with c3: metric_card("Sentimen netral", "1.604", "22,12% dari seluruh komentar")
    with c4: metric_card("Sentimen positif", "2.235", "30,82% dari seluruh komentar")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Distribusi sentimen")
        fig = px.pie(SENTIMEN, names="Sentimen", values="Jumlah", hole=0.55,
                     color="Sentimen",
                     color_discrete_map={"Negatif":"#E76F51","Netral":"#E9C46A","Positif":"#2A9D8F"})
        fig.update_traces(textposition="inside", textinfo="label+percent")
        fig.update_layout(margin=dict(t=15,b=10,l=5,r=5), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Temuan utama")
        st.info("Sentimen negatif merupakan kategori dengan jumlah komentar terbesar, yaitu 3.412 komentar (47,06%).")
        st.write("Sentimen positif berjumlah 2.235 komentar (30,82%), sedangkan sentimen netral berjumlah 1.604 komentar (22,12%).")
        st.write("Pada evaluasi model yang dicatat di notebook, SVM dengan SMOTE memperoleh accuracy 87,66% dan F1-score 86,57%.")

elif page == "Dataset & Rating":
    st.title("Dataset dan Distribusi Rating")
    st.write("Notebook mencatat total 7.251 komentar dengan 11 kolom data, termasuk informasi pengguna, rating, tanggal, komentar, dan tahapan preprocessing.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi rating")
        fig = px.bar(RATING, x="Rating", y="Jumlah", text="Jumlah",
                     color="Jumlah", color_continuous_scale="Blues")
        fig.update_layout(xaxis_title="Rating", yaxis_title="Jumlah komentar",
                          coloraxis_showscale=False, margin=dict(t=20,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Ringkasan rating")
        st.dataframe(RATING, hide_index=True, use_container_width=True)
        st.metric("Rating terbanyak", "5 bintang", "2.622 komentar")

    st.markdown("---")
    st.subheader("Lihat data komentar")
    st.caption("Unggah file CSV hasil pengolahan jika ingin menampilkan baris komentar di dashboard.")
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    local_csv = Path("data/hasil_preprocessing.csv")
    df = None
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"File CSV tidak dapat dibaca: {e}")
    elif local_csv.exists():
        try:
            df = pd.read_csv(local_csv)
        except Exception as e:
            st.error(f"File data/hasil_preprocessing.csv tidak dapat dibaca: {e}")
    if df is not None:
        st.write(f"Jumlah baris: {len(df):,} | Jumlah kolom: {len(df.columns)}")
        st.dataframe(df.head(100), use_container_width=True)
    else:
        st.warning("File data komentar belum diunggah. Grafik rating dan ringkasan dataset tetap dapat dilihat.")

elif page == "Analisis Sentimen":
    st.title("Hasil Analisis Sentimen")
    st.write("Distribusi label sentimen otomatis yang tercantum pada notebook.")
    st.dataframe(SENTIMEN, hide_index=True, use_container_width=True)
    fig = px.bar(SENTIMEN, x="Sentimen", y="Jumlah", text="Jumlah",
                 color="Sentimen",
                 color_discrete_map={"Negatif":"#E76F51","Netral":"#E9C46A","Positif":"#2A9D8F"})
    fig.update_layout(xaxis_title="Kategori sentimen", yaxis_title="Jumlah komentar",
                      showlegend=False, margin=dict(t=20,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Catatan: jumlah dan persentase di atas mengikuti hasil yang tercatat pada notebook analisis.")

elif page == "Evaluasi Model":
    st.title("Evaluasi Model Machine Learning")
    st.write("Data evaluasi model berdasarkan hasil yang tercantum pada notebook.")
    st.caption("Pembagian data: 5.800 data latih dan 1.451 data uji. Ekstraksi fitur menggunakan TF-IDF dengan 5.000 fitur.")
    st.subheader("Perbandingan hasil model")
    st.dataframe(EVALUASI, hide_index=True, use_container_width=True,
                 column_config={
                     "Accuracy": st.column_config.NumberColumn(format="%.2f%%"),
                     "Precision": st.column_config.NumberColumn(format="%.2f%%"),
                     "Recall": st.column_config.NumberColumn(format="%.2f%%"),
                     "F1-Score": st.column_config.NumberColumn(format="%.2f%%")
                 })
    fig = go.Figure()
    for metric in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        fig.add_trace(go.Bar(name=metric, x=EVALUASI["Model"] + " (" + EVALUASI["Balancing"] + ")",
                             y=EVALUASI[metric]))
    fig.update_layout(barmode="group", yaxis_title="Skor (%)", xaxis_title="Model dan balancing",
                      yaxis=dict(range=[0,100]), legend_title="Metrik",
                      margin=dict(t=20,b=90), xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)
    st.success("Hasil terbaik yang tercatat pada perbandingan akhir notebook adalah SVM dengan SMOTE: accuracy 87,66%, precision 86,57%, recall 86,62%, dan F1-score 86,57%.")
    st.caption("Notebook juga menjalankan optimasi hyperparameter menggunakan Optuna pada kombinasi model dan balancing.")

elif page == "Interpretasi SHAP":
    st.title("Interpretasi Model dengan SHAP")
    st.write("Notebook menggunakan SHAP untuk menginterpretasikan model SVM yang telah dioptimasi dengan SMOTE.")
    st.markdown("""
    **Konfigurasi model yang tercatat:**
    - TF-IDF: `max_features=5000`
    - Rentang n-gram: `(1, 3)`
    - Balancing: SMOTE
    - Klasifier: LinearSVC
    - Nilai C: `0.9846738873614566`
    - Kelas: Negatif, Netral, dan Positif
    """)
    st.info("Notebook menyimpan artefak SHAP dalam arsip `hasil_artifacts_mangatoon.zip`. Untuk menampilkan grafik SHAP asli, unggah arsip tersebut pada bagian berikutnya setelah artefak tersedia.")
    artifact = st.file_uploader("Unggah hasil_artifacts_mangatoon.zip (opsional)", type=["zip"])
    if artifact is not None:
        st.success("Arsip berhasil diterima. Grafik SHAP asli belum otomatis ditampilkan oleh versi dashboard awal ini; artefak perlu dihubungkan ke kode visualisasi SHAP dari notebook.")
    st.warning("Halaman ini menampilkan konfigurasi dan informasi artefak. Tidak ada nilai kontribusi fitur yang dibuat-buat.")

st.markdown("---")
st.caption("Dashboard Analisis Sentimen Mangatoon | Hasil berdasarkan notebook penelitian")
