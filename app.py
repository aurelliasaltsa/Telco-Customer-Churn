"""
Dashboard Telco Customer Churn (Streamlit)
Diubah dari notebook: Telco_Customer_Churn.ipynb

Jalankan dengan:
    streamlit run app.py
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAMA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Palet warna
TEAL = "#0E7C86"    # pelanggan bertahan
CORAL = "#E4572E"   # pelanggan churn
INK = "#17233A"
MUTED = "#64748B"
WARNA_CHURN = {"Churn": CORAL, "Tidak Churn": TEAL}

KOLOM_WAJIB = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "Contract", "InternetService", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]

# Variabel yang dianalisis di bagian "Analisis Churn Berdasarkan Kategori"
KOLOM_ANALISIS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "Contract", "InternetService", "PaymentMethod", "TenureGroup",
]

# ----------------------------------------------------------------------
# Gaya tampilan (CSS)
# ----------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;600&display=swap');

.stApp, .stMarkdown, .stTabs button, label, p { font-family: 'DM Sans', sans-serif; }
h1, h2, h3, .hero-title, .kpi-value { font-family: 'Sora', sans-serif !important; letter-spacing: -0.01em; }

.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }

.hero-title { font-size: 2.15rem; font-weight: 700; color: #17233A; line-height: 1.2; margin: 0 0 .4rem 0; }
.hero-sub { color: #64748B; font-size: 1.02rem; max-width: 62ch; margin: 0 0 1.6rem 0; }

.kpi-strip {
    display: grid; grid-template-columns: repeat(4, 1fr);
    background: #FFFFFF; border: 1px solid #D9DFE7; border-radius: 10px;
    margin-bottom: 1.2rem;
}
.kpi { padding: 1.1rem 1.4rem; border-left: 1px solid #E5E9EF; }
.kpi:first-child { border-left: none; }
.kpi-label { color: #64748B; font-size: .86rem; margin-bottom: .25rem; }
.kpi-value { color: #17233A; font-size: 1.9rem; font-weight: 700; line-height: 1.15; }
.kpi-value.churn { color: #E4572E; }
.kpi-note { color: #94A3B8; font-size: .8rem; margin-top: .2rem; }
@media (max-width: 760px) {
    .kpi-strip { grid-template-columns: repeat(2, 1fr); }
    .kpi:nth-child(3) { border-left: none; }
    .kpi:nth-child(n+3) { border-top: 1px solid #E5E9EF; }
}

.insight {
    background: #FFFFFF; border: 1px solid #D9DFE7; border-left: 4px solid #E4572E;
    border-radius: 6px; padding: .9rem 1.2rem; margin-bottom: 1.4rem; color: #17233A;
}

.stTabs [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid #D9DFE7; }
.stTabs [data-baseweb="tab"] { padding: .6rem .1rem; font-weight: 500; }

section[data-testid="stSidebar"] { border-right: 1px solid #D9DFE7; }
.side-brand { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.15rem; color: #17233A; margin-bottom: .2rem; }
.side-sub { color: #64748B; font-size: .85rem; margin-bottom: 1rem; }
.catatan { color: #64748B; font-size: .88rem; margin-top: 1.5rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Memuat & memproses data (sama dengan langkah 2-6 di notebook)
# ----------------------------------------------------------------------
def cari_file_default():
    """Mencari dataset di folder app atau folder dataset (seperti di notebook)."""
    basis = Path(__file__).parent
    kandidat = [
        Path(NAMA_FILE),
        Path("dataset") / NAMA_FILE,
        basis / NAMA_FILE,
        basis / "dataset" / NAMA_FILE,
    ]
    for path in kandidat:
        if path.exists():
            return path
    return None


@st.cache_data(show_spinner="Membaca dataset...")
def baca_csv(isi: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(isi))


def kolom_teks(df: pd.DataFrame):
    return [k for k in df.columns if not pd.api.types.is_numeric_dtype(df[k])]


@st.cache_data(show_spinner="Menyiapkan data...")
def preprocess(df: pd.DataFrame):
    """Mengembalikan (df_clean, info_kualitas)."""
    info = {
        "ukuran_awal": df.shape,
        "duplikat": int(df.duplicated().sum()),
        "missing_awal": df.isnull().sum().to_frame("Jumlah Missing Value"),
    }

    # Nilai kosong berbentuk spasi pada kolom teks
    spasi = {}
    for kolom in kolom_teks(df):
        n = int(df[kolom].astype(str).str.strip().eq("").sum())
        if n > 0:
            spasi[kolom] = n
    info["spasi"] = spasi

    # Salin data agar data asli tetap tersimpan, lalu hapus duplikat
    d = df.copy().drop_duplicates().copy()

    # TotalCharges -> numerik (spasi/kosong menjadi NaN)
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    kosong = d["TotalCharges"].isna()
    info["total_charges_kosong"] = d.loc[kosong, ["customerID", "tenure", "TotalCharges"]]

    # Tenure = 0 -> belum ada akumulasi biaya, sehingga diisi 0
    d.loc[kosong, "TotalCharges"] = 0

    # SeniorCitizen: kode 0/1 -> kategori
    d["SeniorCitizen"] = d["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Rapikan spasi pada kolom kategorik
    for kolom in kolom_teks(d):
        d[kolom] = d[kolom].astype("string").str.strip().astype(object)

    # Pastikan variabel numerik bertipe numerik
    for kolom in ["tenure", "MonthlyCharges", "TotalCharges"]:
        d[kolom] = pd.to_numeric(d[kolom], errors="coerce")

    # Label status churn & kelompok tenure
    d["ChurnStatus"] = d["Churn"].map({"Yes": "Churn", "No": "Tidak Churn"})
    d["ChurnBinary"] = (d["Churn"] == "Yes").astype(int)
    d["TenureGroup"] = pd.cut(
        d["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12 bulan", "13-24 bulan", "25-48 bulan", "49-60 bulan", "Lebih dari 60 bulan"],
    )

    info["missing_akhir"] = d.isnull().sum().to_frame("Jumlah Missing Value")
    info["duplikat_akhir"] = int(d.duplicated().sum())
    info["ukuran_akhir"] = d.shape
    return d, info


@st.cache_data
def tabel_churn_kategori(d: pd.DataFrame) -> pd.DataFrame:
    """Tabel jumlah pelanggan, jumlah churn, dan churn rate per kategori."""
    hasil = []
    for kolom in KOLOM_ANALISIS:
        t = (
            d.groupby(kolom, dropna=False, observed=False)
            .agg(
                JumlahPelanggan=("customerID", "count"),
                JumlahChurn=("ChurnBinary", "sum"),
                ChurnRate=("ChurnBinary", "mean"),
            )
            .reset_index()
        )
        t["ChurnRate"] = t["ChurnRate"] * 100
        t.insert(0, "Variabel", kolom)
        hasil.append(t.rename(columns={kolom: "Kategori"}))
    out = pd.concat(hasil, ignore_index=True)
    out["Kategori"] = out["Kategori"].astype(str)
    return out


def churn_per(d: pd.DataFrame, kolom: str) -> pd.DataFrame:
    t = (
        d.groupby(kolom, observed=False)
        .agg(
            JumlahPelanggan=("customerID", "count"),
            JumlahChurn=("ChurnBinary", "sum"),
            ChurnRate=("ChurnBinary", "mean"),
        )
        .reset_index()
    )
    t["ChurnRate"] = t["ChurnRate"] * 100
    t[kolom] = t[kolom].astype(str)
    return t


# ----------------------------------------------------------------------
# Komponen tampilan
# ----------------------------------------------------------------------
def rapikan(fig, tinggi=380):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=INK),
        title=dict(font=dict(family="Sora, sans-serif", size=15), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E5E9EF", zeroline=False)
    return fig


def tampilkan(fig):
    st.plotly_chart(fig, width="stretch")


def kpi_strip(items):
    sel = "".join(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {kelas}">{nilai}</div>'
        f'<div class="kpi-note">{catatan}</div></div>'
        for label, nilai, catatan, kelas in items
    )
    st.markdown(f'<div class="kpi-strip">{sel}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Sidebar: sumber data & filter
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-brand">📡 Telco Churn</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">Eksplorasi pola pelanggan yang berhenti berlangganan.</div>', unsafe_allow_html=True)

    file_unggah = st.file_uploader("Unggah dataset (CSV)", type="csv", help=f"Nama file asli: {NAMA_FILE}")

# Sumber data: unggahan > file di folder
if file_unggah is not None:
    isi = file_unggah.getvalue()
    sumber = file_unggah.name
else:
    path_default = cari_file_default()
    if path_default is None:
        st.markdown('<div class="hero-title">Dashboard Telco Customer Churn</div>', unsafe_allow_html=True)
        st.info(
            f"Dataset belum ditemukan. Unggah file CSV lewat sidebar, atau letakkan "
            f"`{NAMA_FILE}` di folder yang sama dengan `app.py` (atau di folder `dataset/`)."
        )
        st.stop()
    isi = path_default.read_bytes()
    sumber = path_default.name

df_raw = baca_csv(isi)

hilang = [k for k in KOLOM_WAJIB if k not in df_raw.columns]
if hilang:
    st.error(f"Kolom berikut tidak ada di dataset: {', '.join(hilang)}. Pastikan file adalah dataset Telco Customer Churn.")
    st.stop()

df_clean, info = preprocess(df_raw)

with st.sidebar:
    st.caption(f"Sumber: {sumber}")
    st.markdown("**Filter pelanggan**")

    t_min, t_max = int(df_clean["tenure"].min()), int(df_clean["tenure"].max())
    rentang_tenure = st.slider("Lama berlangganan (bulan)", t_min, t_max, (t_min, t_max))

    filter_kategori = {}
    for label, kolom in [
        ("Jenis kontrak", "Contract"),
        ("Layanan internet", "InternetService"),
        ("Metode pembayaran", "PaymentMethod"),
        ("Gender", "gender"),
        ("Senior citizen", "SeniorCitizen"),
    ]:
        pilihan = sorted(df_clean[kolom].dropna().unique().tolist())
        filter_kategori[kolom] = st.multiselect(label, pilihan, default=pilihan)

# Terapkan filter
mask = df_clean["tenure"].between(*rentang_tenure)
for kolom, nilai in filter_kategori.items():
    mask &= df_clean[kolom].isin(nilai)
d = df_clean[mask]

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<div class="hero-title">Pelanggan seperti apa yang cenderung berhenti?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Dashboard interaktif dari data Telco Customer Churn: '
    "bandingkan churn rate berdasarkan kontrak, layanan, tagihan, dan lama berlangganan.</div>",
    unsafe_allow_html=True,
)

if d.empty:
    st.warning("Tidak ada pelanggan yang cocok dengan filter. Longgarkan filter di sidebar.")
    st.stop()

# ----------------------------------------------------------------------
# KPI (langkah 7 di notebook)
# ----------------------------------------------------------------------
jumlah_pelanggan = len(d)
jumlah_churn = int((d["Churn"] == "Yes").sum())
jumlah_tidak_churn = int((d["Churn"] == "No").sum())
churn_rate = jumlah_churn / jumlah_pelanggan * 100

kpi_strip([
    ("Total pelanggan", f"{jumlah_pelanggan:,}", f"dari {len(df_clean):,} setelah preprocessing", ""),
    ("Pelanggan churn", f"{jumlah_churn:,}", "berhenti berlangganan", ""),
    ("Pelanggan bertahan", f"{jumlah_tidak_churn:,}", "masih berlangganan", ""),
    ("Churn rate", f"{churn_rate:.2f}%", "churn ÷ total pelanggan", "churn"),
])

# Kalimat ringkasan otomatis (mengikuti filter)
kalimat = [f"Dari <b>{jumlah_pelanggan:,}</b> pelanggan terpilih, <b>{churn_rate:.1f}%</b> berhenti berlangganan."]
kontrak = churn_per(d, "Contract")
if len(kontrak) > 1:
    teratas = kontrak.sort_values("ChurnRate", ascending=False).iloc[0]
    kalimat.append(
        f"Kontrak <b>{teratas['Contract']}</b> punya churn rate tertinggi "
        f"(<b>{teratas['ChurnRate']:.1f}%</b>)."
    )
rata = d.groupby("Churn")["MonthlyCharges"].mean()
if {"Yes", "No"} <= set(rata.index):
    kalimat.append(
        f"Rata-rata tagihan bulanan pelanggan churn <b>{rata['Yes']:.1f}</b> "
        f"vs <b>{rata['No']:.1f}</b> pada yang bertahan."
    )
st.markdown(f'<div class="insight">{" ".join(kalimat)}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Tab
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["Ringkasan", "Tagihan & lama berlangganan", "Churn per kategori", "Data & kualitas"]
)

# ---- Tab 1: Ringkasan (8.1, 8.2) -------------------------------------
with tab1:
    kiri, kanan = st.columns([1, 1.4])

    with kiri:
        dist = d["ChurnStatus"].value_counts().reset_index()
        dist.columns = ["Status", "Jumlah"]
        fig = px.pie(
            dist, names="Status", values="Jumlah", hole=0.62,
            color="Status", color_discrete_map=WARNA_CHURN,
            title="Distribusi status churn",
        )
        fig.update_traces(textinfo="percent", textfont_size=14, sort=False)
        tampilkan(rapikan(fig, 400))

    with kanan:
        pisah = st.toggle("Pisahkan berdasarkan status churn", value=True)
        if pisah:
            fig = px.histogram(
                d, x="tenure", color="ChurnStatus", nbins=30, barmode="overlay",
                opacity=0.7, color_discrete_map=WARNA_CHURN,
                title="Distribusi lama berlangganan",
                labels={"tenure": "Tenure (bulan)", "ChurnStatus": "Status"},
            )
        else:
            fig = px.histogram(
                d, x="tenure", nbins=30, color_discrete_sequence=[TEAL],
                title="Distribusi lama berlangganan",
                labels={"tenure": "Tenure (bulan)"},
            )
        fig.update_yaxes(title="Jumlah pelanggan")
        tampilkan(rapikan(fig, 400))

    tg = churn_per(d, "TenureGroup")
    fig = px.bar(
        tg, x="TenureGroup", y="ChurnRate", text=tg["ChurnRate"].map("{:.1f}%".format),
        color_discrete_sequence=[CORAL], title="Churn rate menurut kelompok lama berlangganan",
        labels={"TenureGroup": "Kelompok tenure", "ChurnRate": "Churn rate (%)"},
        hover_data={"JumlahPelanggan": True, "JumlahChurn": True},
    )
    fig.update_traces(textposition="outside")
    fig.add_hline(y=churn_rate, line_dash="dot", line_color=MUTED,
                  annotation_text=f"rata-rata {churn_rate:.1f}%", annotation_position="top right")
    tampilkan(rapikan(fig, 380))

# ---- Tab 2: Tagihan & tenure (8.3, 8.6, 8.7) -------------------------
with tab2:
    kiri, kanan = st.columns(2)

    with kiri:
        fig = px.box(
            d, x="ChurnStatus", y="MonthlyCharges", color="ChurnStatus",
            color_discrete_map=WARNA_CHURN, title="Monthly charges menurut status churn",
            labels={"ChurnStatus": "Status", "MonthlyCharges": "Monthly charges"},
        )
        fig.update_layout(showlegend=False)
        tampilkan(rapikan(fig, 400))

    with kanan:
        rata_biaya = (
            d.groupby("ChurnStatus")["MonthlyCharges"].mean().reset_index(name="Rata-rata")
        )
        fig = px.bar(
            rata_biaya, x="ChurnStatus", y="Rata-rata", color="ChurnStatus",
            color_discrete_map=WARNA_CHURN, text=rata_biaya["Rata-rata"].map("{:.2f}".format),
            title="Rata-rata monthly charges",
            labels={"ChurnStatus": "Status", "Rata-rata": "Rata-rata monthly charges"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False)
        tampilkan(rapikan(fig, 400))

    fig = px.scatter(
        d, x="tenure", y="MonthlyCharges", color="ChurnStatus",
        color_discrete_map=WARNA_CHURN, opacity=0.55,
        title="Tenure dan monthly charges menurut status churn",
        labels={"tenure": "Tenure (bulan)", "MonthlyCharges": "Monthly charges", "ChurnStatus": "Status"},
        hover_data=["customerID", "Contract", "InternetService"],
    )
    tampilkan(rapikan(fig, 460))

# ---- Tab 3: Churn per kategori (8.4, 8.5, bagian 9) ------------------
with tab3:
    kiri, kanan = st.columns(2)

    for kolom_ui, kolom, judul in [
        (kiri, "Contract", "Churn rate menurut jenis kontrak"),
        (kanan, "InternetService", "Churn rate menurut layanan internet"),
    ]:
        with kolom_ui:
            t = churn_per(d, kolom).sort_values("ChurnRate", ascending=False)
            fig = px.bar(
                t, x=kolom, y="ChurnRate", text=t["ChurnRate"].map("{:.1f}%".format),
                color_discrete_sequence=[CORAL], title=judul,
                labels={kolom: "", "ChurnRate": "Churn rate (%)"},
                hover_data={"JumlahPelanggan": True, "JumlahChurn": True},
            )
            fig.update_traces(textposition="outside")
            fig.add_hline(y=churn_rate, line_dash="dot", line_color=MUTED)
            tampilkan(rapikan(fig, 380))

    st.markdown("#### Jelajahi variabel lain")
    pilih = st.selectbox(
        "Pilih variabel", KOLOM_ANALISIS,
        index=KOLOM_ANALISIS.index("PaymentMethod"),
    )
    t = churn_per(d, pilih)
    if pilih != "TenureGroup":
        t = t.sort_values("ChurnRate")
    fig = px.bar(
        t, y=pilih, x="ChurnRate", orientation="h",
        text=t["ChurnRate"].map("{:.1f}%".format),
        color_discrete_sequence=[CORAL], title=f"Churn rate menurut {pilih}",
        labels={pilih: "", "ChurnRate": "Churn rate (%)"},
        hover_data={"JumlahPelanggan": True, "JumlahChurn": True},
    )
    fig.update_traces(textposition="outside")
    fig.add_vline(x=churn_rate, line_dash="dot", line_color=MUTED,
                  annotation_text=f"rata-rata {churn_rate:.1f}%")
    fig.update_xaxes(showgrid=True, gridcolor="#E5E9EF")
    fig.update_yaxes(showgrid=False)
    tampilkan(rapikan(fig, 120 + 60 * len(t)))

    st.markdown("#### Tabel churn per kategori")
    tabel = tabel_churn_kategori(d)
    st.dataframe(
        tabel, hide_index=True, width="stretch",
        column_config={
            "JumlahPelanggan": st.column_config.NumberColumn("Jumlah pelanggan"),
            "JumlahChurn": st.column_config.NumberColumn("Jumlah churn"),
            "ChurnRate": st.column_config.ProgressColumn(
                "Churn rate (%)", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )

# ---- Tab 4: Data & kualitas (bagian 3-6, 10) -------------------------
with tab4:
    k1, k2, k3 = st.columns(3)
    k1.metric("Ukuran data awal", f"{info['ukuran_awal'][0]:,} × {info['ukuran_awal'][1]}")
    k2.metric("Data duplikat", f"{info['duplikat']:,}")
    k3.metric("Ukuran setelah preprocessing", f"{info['ukuran_akhir'][0]:,} × {info['ukuran_akhir'][1]}")

    st.markdown("#### Pemeriksaan kualitas data")
    kiri, kanan = st.columns(2)
    with kiri:
        st.caption("Missing value sebelum preprocessing")
        st.dataframe(info["missing_awal"], width="stretch")
        if info["spasi"]:
            for kolom, n in info["spasi"].items():
                st.warning(f"**{kolom}**: {n} nilai kosong berbentuk spasi.")
    with kanan:
        st.caption("Baris dengan TotalCharges kosong (diisi 0 karena tenure = 0)")
        if info["total_charges_kosong"].empty:
            st.success("Tidak ada TotalCharges yang kosong.")
        else:
            st.dataframe(info["total_charges_kosong"], hide_index=True, width="stretch")

    st.markdown("#### Statistik deskriptif")
    st.dataframe(
        d[["tenure", "MonthlyCharges", "TotalCharges"]].describe().T,
        width="stretch",
    )

    st.markdown("#### Pratinjau dataset bersih")
    st.dataframe(d.drop(columns=["ChurnBinary"]).head(100), hide_index=True, width="stretch")

    st.markdown("#### Unduh hasil")
    u1, u2 = st.columns(2)
    u1.download_button(
        "Unduh dataset bersih (CSV)",
        d.to_csv(index=False).encode("utf-8"),
        file_name="telco_churn_clean.csv", mime="text/csv", width="stretch",
    )
    u2.download_button(
        "Unduh tabel churn per kategori (CSV)",
        tabel_churn_kategori(d).to_csv(index=False).encode("utf-8"),
        file_name="tabel_churn_per_kategori.csv", mime="text/csv", width="stretch",
    )

st.markdown(
    '<div class="catatan">Catatan: hasil di dashboard ini adalah eksplorasi awal. '
    "Perbedaan atau pola yang terlihat belum dapat diartikan sebagai hubungan sebab-akibat.</div>",
    unsafe_allow_html=True,
)
