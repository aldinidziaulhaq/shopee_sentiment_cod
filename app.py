import json, os, re
from functools import lru_cache
from collections import Counter
import joblib, pandas as pd, plotly.express as px, streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ---------- Preprocessing (harus sama dengan di notebook) ----------
_stemmer = StemmerFactory().create_stemmer()
_NEGASI = {"tidak", "tak", "bukan", "belum", "jangan", "kurang", "tanpa"}
_STOP = set(StopWordRemoverFactory().get_stop_words()) - _NEGASI

SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "tdk": "tidak", "g": "tidak", "yg": "yang", "dgn": "dengan", "dg": "dengan",
    "bgt": "banget", "bgus": "bagus", "bagu": "bagus", "mantap": "bagus", "mantul": "bagus",
    "sy": "saya", "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "karna": "karena", "jg": "juga", "utk": "untuk", "tp": "tapi",
    "trs": "terus", "cod": "cod", "brg": "barang", "brgnya": "barang", "kurir": "kurir",
    "lg": "lagi", "aja": "saja", "kyk": "seperti", "kayak": "seperti", "recomended": "rekomendasi",
    "recommended": "rekomendasi", "thx": "terima kasih", "makasih": "terima kasih",
}

@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _stemmer.stem(word)

def clean_text(text, stem: bool = True) -> str:
    """lowercase -> hapus url/angka/simbol -> normalisasi slang -> tokenisasi
    -> stopword removal -> stemming -> gabung kembali."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    tokens = text.split()
    tokens = [SLANG.get(t, t) for t in tokens]
    tokens = " ".join(tokens).split()
    tokens = [t for t in tokens if t not in _STOP and len(t) > 1]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)

# ---------- Aplikasi ----------
st.set_page_config(page_title="Sentimen Shopee COD", layout="wide")

# ---------- CSS Sederhana ----------
st.markdown("""
<style>
    /* Latar belakang utama */
    .stApp {
        background-color: #f8f9fa;
    }

    /* Ruang atas halaman */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Kartu metrik (Total, Positif, Negatif) */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem 1.25rem;
    }

    /* Tab navigasi */
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        padding: 0.6rem 1rem;
    }

    /* Tombol aksi & download */
    .stButton > button, .stDownloadButton > button {
        background-color: #ee4d2d;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        padding: 0.45rem 1.2rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #d73211;
        color: #ffffff;
    }

    /* Area input teks */
    .stTextArea textarea {
        border-radius: 6px;
        border: 1px solid #d1d5db;
    }
</style>
""", unsafe_allow_html=True)

LBL = {1: "Positif", 0: "Negatif"}
COLORS = {"Positif": "#2e9e5b", "Negatif": "#d64545"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_sentimen.pkl")
SAMPLE_PATH = os.path.join(BASE_DIR, "contoh_ulasan.csv")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"File model tidak ditemukan di: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_data(show_spinner=False)
def predict_df(texts: tuple):
    model = load_model()
    clean = [clean_text(t) for t in texts]
    pred = model.predict(clean)
    try:
        score = model.decision_function(clean)
    except Exception:
        score = None
    return clean, pred, score

def top_words(series, n=15):
    c = Counter(w for t in series for w in t.split())
    return pd.DataFrame(c.most_common(n), columns=["kata", "jumlah"])

st.title("Dashboard Analisis Sentimen Ulasan Shopee COD")
st.caption("Tugas Besar NLP · TF-IDF + Machine Learning · Bahasa Indonesia")
model = load_model()
tab1, tab2, tab3 = st.tabs(["Dashboard (upload CSV)", "Coba satu komentar", "Evaluasi model"])

with tab1:
    up = st.file_uploader("Upload CSV ulasan", type="csv")
    use_sample = st.checkbox("Pakai contoh data (contoh_ulasan.csv)", value=up is None and os.path.exists(SAMPLE_PATH))
    df = pd.read_csv(up) if up else (pd.read_csv(SAMPLE_PATH) if use_sample else None)

    if df is not None:
        col = st.selectbox("Kolom teks ulasan", df.columns, index=list(df.columns).index("text") if "text" in df.columns else 0)
        df = df.dropna(subset=[col]).copy()
        with st.spinner("Memproses..."):
            clean, pred, score = predict_df(tuple(df[col].astype(str)))
        df["clean"], df["sentimen"] = clean, [LBL[p] for p in pred]
        n = len(df); pos = (df.sentimen == "Positif").sum(); neg = n - pos
        a, b, c = st.columns(3)
        a.metric("Total ulasan", f"{n:,}")
        b.metric("Positif", f"{pos:,}", f"{pos/n:.1%}")
        c.metric("Negatif", f"{neg:,}", f"-{neg/n:.1%}", delta_color="inverse")
        l, r = st.columns(2)
        l.plotly_chart(px.pie(df, names="sentimen", hole=.45, color="sentimen", color_discrete_map=COLORS,
                              title="Proporsi sentimen"), use_container_width=True)
        s = st.radio("Kata teratas dari ulasan:", ["Positif", "Negatif"], horizontal=True)
        tw = top_words(df.loc[df.sentimen == s, "clean"])
        r.plotly_chart(px.bar(tw, x="jumlah", y="kata", orientation="h", title=f"Kata teratas - {s}",
                              color_discrete_sequence=[COLORS[s]]).update_yaxes(autorange="reversed"),
                       use_container_width=True)
        st.subheader("Tabel hasil")
        flt = st.multiselect("Filter sentimen", ["Positif", "Negatif"], default=["Positif", "Negatif"])
        view = df[df.sentimen.isin(flt)][[col, "sentimen"]]
        st.dataframe(view, use_container_width=True, height=300)
        st.download_button("Download hasil (CSV)", df.drop(columns="clean").to_csv(index=False).encode(), "hasil_sentimen.csv")
    else:
        st.info("Upload CSV berisi kolom ulasan untuk melihat dashboard.")

with tab2:
    txt = st.text_area("Tulis komentar tentang Shopee COD:", "Barang sampai cepat, kurir ramah, bayar di tempat aman")
    if st.button("Analisis"):
        c = clean_text(txt)
        p = model.predict([c])[0]
        st.markdown(f"### Hasil: **:{'green' if p==1 else 'red'}[{LBL[p]}]**")
        st.caption(f"Teks setelah preprocessing: `{c}`")

with tab3:
    if os.path.exists(METRICS_PATH):
        m = json.load(open(METRICS_PATH))
        st.write(f"Model terbaik: **{m['best_model']}** · data: {m['n_data']:,} (positif {m['n_pos']:,} / negatif {m['n_neg']:,})")
        st.dataframe(pd.DataFrame(m["table"]), use_container_width=True)
    else:
        st.warning("metrics.json tidak ditemukan.")