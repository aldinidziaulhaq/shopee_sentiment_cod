"""
Dashboard Analisis Sentimen Ulasan Shopee tentang Layanan COD
TF-IDF (unigram + bigram) dengan Multinomial Naive Bayes dan Logistic Regression.

Seluruh pipeline (audit data, preprocessing, pelatihan, evaluasi, prediksi) berada di file ini.
Satu-satunya file lain yang dibutuhkan adalah CSV ulasan:
    Data_ulasan_Shopee_tentang_COD.csv   (kolom: userName, score, at, content)

Jalankan:  streamlit run app.py
"""

import hashlib
import re
from collections import Counter
from pathlib import Path

import emoji
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import binomtest
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from wordcloud import WordCloud

BASE = Path(__file__).resolve().parent
NAMA_CSV = ["Data_ulasan_Shopee_tentang_COD.csv", "Data ulasan Shopee tentang COD.csv"]

SEED = 42
LABEL_MAP = {0: "Negatif", 1: "Positif"}
WARNA = {"Negatif": "#E57373", "Positif": "#81C784", "Netral": "#FFD54F"}

CONTOH_TEKS = {
    "Pilih contoh teks": "",
    "Positif - COD membantu": "COD sangat membantu, barang sampai aman dan kurir ramah",
    "Negatif - paket ditolak": "Saya kecewa banget, paket COD ditolak terus padahal alamat sudah benar",
    "Campuran - ongkir mahal": "Aplikasinya bagus tapi ongkir COD mahal banget",
    "Negatif - COD hilang": "Kenapa sekarang tidak bisa COD? tolong diperbaiki",
    "Positif - belanja mudah": "Makasih shopee, belanja pakai COD jadi lebih mudah",
}

st.set_page_config(page_title="Dashboard Sentimen COD Shopee", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.2);
        padding: 14px 16px; border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ======================================================================
# 1. KAMUS PREPROCESSING
# ======================================================================
KAMUS_SLANG = {
    # --- kata hubung, preposisi & partikel ---
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "dngn": "dengan", "dar": "dari",
    "sm": "sama", "sma": "sama", "sama": "sama",
    "utk": "untuk", "untk": "untuk", "tuk": "untuk", "dr": "dari", "dri": "dari",
    "krn": "karena", "karna": "karena", "karana": "karena", "krna": "karena",
    "coz": "karena", "bcz": "karena", "cuz": "karena", "karena": "karena",
    "tp": "tapi", "tpi": "tapi", "tapii": "tapi", "tap": "tapi",
    "jg": "juga", "jga": "juga", "jugaa": "juga", "ja": "juga",
    "truss": "terus", "trz": "terus", "trus": "terus", "trs": "terus",
    "ato": "atau", "atw": "atau", "dn": "dan", "sdgkan": "sedangkan", "sdangkan": "sedangkan",
    "dlm": "dalam", "pd": "pada", "tsb": "tersebut", "sbg": "sebagai", "kpd": "kepada",
    "apa": "apa", "ma": "mau", "mo": "mau", "mw": "mau", "mau": "mau",

    # --- negasi & aspek ---
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "kaga": "tidak", "kagak": "tidak",
    "ngga": "tidak", "nggak": "tidak", "ngak": "tidak", "ngk": "tidak", "nggk": "tidak",
    "nga": "tidak", "nda": "tidak", "kgk": "tidak", "gx": "tidak", "tdk": "tidak",
    "tidk": "tidak", "enggak": "tidak", "engga": "tidak", "enga": "tidak", "ndak": "tidak",
    "tak": "tidak", "gpp": "tidak apa-apa",
    "gakbisa": "tidak bisa", "gabisa": "tidak bisa", "gbisa": "tidak bisa", "gbs": "tidak bisa",
    "gaada": "tidak ada", "gada": "tidak ada", "gausah": "tidak usah",
    "gatau": "tidak tahu", "gamau": "tidak mau",
    "tampa": "tanpa", "tnpa": "tanpa", "blm": "belum", "blom": "belum", "blum": "belum",
    "belom": "belum", "jgn": "jangan", "jngan": "jangan", "jngn": "jangan", "jagan": "jangan",

    # --- waktu, salam & partikel ---
    "udah": "sudah", "udh": "sudah", "dah": "sudah", "sdh": "sudah", "uda": "sudah",
    "ud": "sudah", "suda": "sudah", "stlah": "setelah", "sblm": "sebelum",
    "skrg": "sekarang", "skrng": "sekarang", "skarang": "sekarang", "sekrang": "sekarang",
    "kmrn": "kemarin", "kemaren": "kemarin", "bsk": "besok",
    "hr": "hari", "bln": "bulan", "th": "tahun", "wktu": "waktu", "tgl": "tanggal",
    "dlu": "dulu", "dl": "dulu", "duluu": "dulu",
    "sebelum": "sebelum", "sebelumnya": "sebelum",
    "jd": "jadi", "jdi": "jadi", "jdii": "jadi",
    "lg": "lagi", "lgi": "lagi", "msh": "masih", "mas": "masih",
    "slmt": "selamat", "slamat": "selamat", "mlm": "malam", "malm": "malam",
    "mhon": "mohon", "mhn": "mohon", "mohon": "mohon",
    "dung": "dong", "dong": "dong",
    "diperhatikan": "perhatian", "perhatikan": "perhatian", "perhatian": "perhatian",
    "memperhatikan": "perhatian",
    "smoga": "semoga", "moga": "semoga", "semoga": "semoga",
    "tq": "terima kasih", "thx": "terima kasih", "tks": "terima kasih",
    "dech": "deh", "dehh": "deh", "hadeuh": "aduh", "haduh": "aduh",
    "nah": "nah", "lh": "lah", "nyah": "nya", "nyaa": "nya", "nh": "nya",

    # --- kata kerja ---
    "bs": "bisa", "bsa": "bisa", "bisaa": "bisa", "bisa": "bisa",
    "pake": "pakai", "pakek": "pakai", "pke": "pakai", "pkai": "pakai", "pk": "pakai",
    "dipake": "dipakai", "digunain": "digunakan", "make": "pakai", "makek": "pakai",
    "dpt": "dapat", "dapet": "dapat", "dpet": "dapat",
    "bli": "beli", "byr": "bayar", "byar": "bayar", "tf": "transfer", "tranfer": "transfer",
    "chek": "cek", "check": "cek", "ngecek": "cek", "cekout": "checkout",
    "chekout": "checkout", "co": "checkout", "checkout": "checkout",
    "donlot": "download", "uninstal": "uninstall", "diupdate": "update",
    "ngirim": "kirim", "pngiriman": "pengiriman", "pngirimannya": "pengirimannya",
    "pengirimanya": "pengirimannya", "kembaliin": "kembalikan", "balikin": "kembalikan",
    "balikkin": "kembalikan", "dibalikin": "dikembalikan",
    "batalin": "batalkan", "dibatalin": "dibatalkan", "nolak": "tolak",
    "nyari": "cari", "liat": "lihat", "dteng": "datang",
    "bilang": "beri tahu", "ngasih": "beri", "ksih": "beri", "ksh": "beri",
    "kasi": "beri", "kasib": "kasih", "nganter": "antar", "ngantar": "antar",
    "nganterin": "antar", "anterin": "antar", "nungguin": "tunggu", "tungguin": "tunggu",
    "nunggu": "tunggu", "pesen": "pesan", "mesen": "pesan", "mesan": "pesan",
    "pesana": "pesanan", "pemesanan": "pesanan", "memesan": "pesan",
    "nympk": "sampai", "sampai": "sampai",
    "blanja": "belanja", "belanaja": "belanja", "blnja": "belanja", "belnja": "belanja",
    "hub": "hubungi", "hubungin": "hubungi", "tlpn": "telepon", "tlp": "telepon",
    "telfon": "telepon", "telpon": "telepon", "menelfon": "menelepon",
    "konfirm": "konfirmasi", "komplin": "komplain", "komplen": "komplain",
    "bls": "balas", "ngerti": "mengerti", "bkin": "bikin", "apus": "hapus",
    "ubah": "rubah", "ganti": "rubah", "masukin": "masukkan", "nerima": "terima",
    "nanya": "tanya", "ngambil": "ambil", "ngapain": "apa", "ngawur": "asalan",
    "benerin": "benahi", "aktifin": "aktifkan", "banyakin": "banyakkan",
    "tambahin": "tambahkan", "turunin": "turunkan", "dsruh": "disuruh",
    "ngerefresh": "refresh", "ngomel": "komplain", "ngutang": "berhutang",
    "ngerasa": "merasa", "mengunakan": "menggunakan", "maen": "main",
    "usahain": "usahakan", "cobak": "coba", "tlong": "tolong", "plis": "tolong",
    "tanya": "tanya", "tahu": "tahu", "tau": "tahu", "setau": "tahu", "taunya": "tahu",

    # --- kata sifat & keterangan ---
    "pdhl": "padahal", "pdahal": "padahal", "padhal": "padahal", "pdhal": "padahal",
    "padahl": "padahal", "bener": "benar", "bner": "benar", "beneran": "benar-benar",
    "sbnrnya": "sebenarnya", "sebenernya": "sebenarnya", "males": "malas",
    "mlss": "malas", "mager": "malas", "hrs": "harus", "hrus": "harus",
    "emg": "memang", "emang": "memang", "mmg": "memang", "emng": "memang",
    "knp": "kenapa", "knpa": "kenapa", "knapa": "kenapa",
    "gimana": "bagaimana", "gmn": "bagaimana", "gimna": "bagaimana",
    "gmna": "bagaimana", "gimaana": "bagaimana", "gimanaa": "bagaimana",
    "gmana": "bagaimana", "kayak": "seperti", "kyak": "seperti", "kaya": "seperti",
    "kek": "seperti", "ky": "seperti", "kyk": "seperti", "sperti": "seperti",
    "spt": "seperti", "seperti": "seperti", "segitu": "seperti itu",
    "sampe": "sampai", "smpe": "sampai", "smpai": "sampai", "sampek": "sampai",
    "ampe": "sampai", "nyampe": "sampai", "nyampai": "sampai", "nyampek": "sampai",
    "lwat": "lewat", "dateng": "datang", "dtg": "datang", "dtng": "datang",
    "mlah": "malah", "mlh": "malah", "bknnya": "bukannya", "bkn": "bukan",
    "mngkn": "mungkin", "mgkn": "mungkin", "prnh": "pernah", "pernh": "pernah",
    "sndri": "sendiri", "slalu": "selalu", "sllu": "selalu", "sll": "selalu",
    "ttp": "tetap", "ttep": "tetap", "tetep": "tetap", "lgsg": "langsung",
    "gsg": "langsung", "cpat": "cepat", "cpt": "cepat", "cepet": "cepat",
    "gercep": "cepat", "lma": "lama", "slah": "salah", "jelass": "jelas",
    "bgini": "begini", "kcl": "kecil", "gede": "besar", "mah": "mahal",
    "gampang": "mudah", "muda": "mudah", "baguss": "bagus", "bgs": "bagus",
    "bgus": "bagus", "mantul": "mantap", "manteb": "mantap", "mantaf": "mantap",
    "jos": "bagus", "siip": "bagus", "parahh": "parah", "lelet": "lambat",
    "lot": "lambat", "slow": "lambat", "ngelag": "lemot", "ngeleg": "lemot",
    "ngebug": "error", "lag": "lemot", "eror": "error", "sistim": "sistem",
    "sitem": "sistem", "kurrir": "kurir", "chekout": "checkout", "boong": "bohong",
    "nipu": "tipu", "palsu": "palsu", "ggal": "gagal", "tuntas": "selesai",
    "kcewa": "kecewa", "sebel": "kesal", "kesel": "kesal", "nyesel": "menyesal",
    "ngeselin": "kesal",
    "sesal": "menyesal", "burunk": "buruk", "burkn": "buruk", "jelek": "buruk",
    "sumah": "sumpah", "sesewatu": "sesuatu", "inimah": "ini", "doang": "saja",
    "doank": "saja", "sok": "saja", "aj": "aja", "ajah": "aja", "cuma": "hanya",
    "cm": "hanya", "cuman": "hanya", "cma": "hanya", "klo": "kalau",
    "kl": "kalau", "kalo": "kalau", "klu": "kalau", "klau": "kalau", "klw": "kalau",
    "kalok": "kalau", "bnyak": "banyak", "byk": "banyak", "banyk": "banyak", "bnya": "banyak",
    "dikit": "sedikit", "grtis": "gratis", "bbrp": "beberapa", "bbrpa": "beberapa",
    "smua": "semua", "mkin": "makin", "depa": "depan",
    "mulu": "selalu", "ruwet": "ribet", "ngotak": "akal", "muas": "puas",
    "alas": "alasan", "sedia": "sediakan", "sangat": "sangat", "banget": "sangat",
    "kebangetan": "sangat", "mantap": "mantap", "suka": "suka", "sukaa": "suka",
    "sukak": "suka", "anehh": "aneh", "sihh": "sih", "kdg": "kadang",
    "ta": "tidak", "jaman": "zaman", "kwalitas": "kualitas", "berkwalitas": "berkualitas",
    "propesional": "profesional", "simpel": "sederhana",
    "simple": "sederhana", "komplit": "lengkap", "recommended": "direkomendasikan",
    "betah": "nyaman", "asik": "menyenangkan", "asyik": "menyenangkan",
    "happy": "senang", "senang": "senang", "santai": "tenang", "top": "bagus",
    "best": "terbaik", "good": "bagus", "great": "bagus", "lucu": "lucu",

    # --- pronomina & partikel informal ---
    "sy": "saya", "sya": "saya", "aku": "saya", "aq": "saya", "gw": "saya",
    "gue": "saya", "gua": "saya", "ku": "saya", "lu": "kamu", "kamu": "kamu",
    "kalian": "kalian", "ny": "nya", "ni": "ini", "tu": "itu", "ko": "kok",
    "disana": "di sana",
    "mu": "mau", "spa": "siapa", "siapa": "siapa",
    "sp": "shopeepay", "sopa": "shopee", "sope": "shopee", "shoppy": "shopee",
    "shopiee": "shopee",

    # --- penguat, kuantitas & kata benda umum ---
    "banget": "sangat", "bgtt": "sangat", "bnget": "sangat", "bgt": "sangat", "bget": "sangat", "bngt": "sangat",
    "bangat": "sangat", "bangett": "sangat", "sngat": "sangat", "sangt": "sangat",
    "skali": "sekali", "skli": "sekali", "mksh": "terima kasih",
    "makasih": "terima kasih", "terimakasih": "terima kasih",
    "terimakasi": "terima kasih", "trimakasih": "terima kasih",
    "trima": "terima", "makas": "terima kasih", "makasi": "terima kasih",
    "makasii": "terima kasih", "makasie": "terima kasih", "trims": "terima kasih",
    "trim": "terima kasih", "tengkyu": "terima kasih", "thanks": "terima kasih",
    "thank": "terima kasih", "org": "orang", "brg": "barang", "brng": "barang",
    "brang": "barang", "pket": "paket", "pkt": "paket", "lbh": "lebih",
    "lbih": "lebih", "hrg": "harga", "rmh": "rumah", "tmpt": "tempat",
    "negri": "negeri", "vitur": "fitur", "kranjang": "keranjang",
    "bntang": "bintang", "apalgi": "apalagi", "jt": "juta", "rb": "ribu",
    "jln": "jalan", "jl": "jalan", "mnt": "minta", "brp": "berapa",
    "kaka": "kak", "kakak": "kak", "watu": "satu", "sewatu": "sesuatu",
    "wa": "whatsapp", "tlg": "tolong", "cs": "customer service",
    "cust": "customer", "adminnya": "admin", "bos": "atasan", "boss": "atasan",

    # --- istilah domain (e-commerce / Shopee / ekspedisi / pembayaran) & typo ---
    "apk": "aplikasi", "apl": "aplikasi", "app": "aplikasi", "apps": "aplikasi",
    "aplikasinya": "aplikasi", "shoppe": "shopee", "shope": "shopee",
    "shoope": "shopee", "shopie": "shopee", "shopeee": "shopee",
    "shoppee": "shopee", "shoppi": "shopee", "shopi": "shopee", "sopi": "shopee",
    "soppe": "shopee", "sopy": "shopee", "sopee": "shopee", "shopy": "shopee",
    "shoopee": "shopee", "shopping": "belanja", "shoping": "belanja",
    "dishopee": "di shopee", "dishoppe": "di shopee", "olshop": "toko online",
    "shopeepay": "shopeepay", "shopepay": "shopeepay", "shoopepay": "shopeepay",
    "spay": "shopeepay", "spx": "express", "spayleter": "shopeepaylater", "splater": "shopeepaylater",
    "spaylater": "shopeepaylater", "payleter": "shopeepaylater",
    "latter": "shopeepaylater", "leter": "shopeepaylater", "later": "shopeepaylater",
    "paylater": "shopeepaylater", "codan": "cod", "cod": "cod",
    "seler": "penjual", "pnjual": "penjual", "pmbeli": "pembeli",
    "costumer": "customer", "buyer": "pembeli", "dropship": "dropshipper",
    "dropshiper": "dropshipper", "hp": "handphone", "hape": "handphone",
    "dihp": "di handphone", "ponsel": "handphone",
    "verivikasi": "verifikasi", "verifikasi": "verifikasi", "mbanking": "mobile banking",
    "indomart": "indomaret", "alfa": "alfamart", "nomer": "nomor",
    "ekpedisi": "ekspedisi", "expedisi": "ekspedisi", "expedisinya": "ekspedisi",
    "expres": "express", "ekspress": "express", "xpress": "express", "ekspres": "express",
    "ongkirnya": "ongkir", "ongkos": "ongkir", "freeong": "gratis ongkir",
    "slowrespon": "lambat respon", "msalah": "masalah", "mslh": "masalah",
    "voucer": "voucher", "vocher": "voucher", "vocer": "voucher",
    "vhoucer": "voucher", "voucernya": "voucher", "ptongan": "potongan",
    "disko": "diskon", "discont": "diskon", "discount": "diskon",
    "komplen": "komplain", "komplin": "komplain", "retur": "retur",
    "topup": "top up", "email": "email", "spinjam": "pinjaman",
    "delivery": "pengiriman", "service": "layanan", "servis": "layanan",
    "resi": "resi", "lapak": "toko", "kargo": "kargo", "kupon": "kupon",
}

# Kata negasi, kontras, dan kemampuan dipertahankan agar polaritas tidak hilang
KATA_DIPERTAHANKAN = {
    "tidak", "tak", "bukan", "belum", "tanpa", "jangan",
    "bisa", "dapat", "tapi", "tetapi", "namun", "hanya",
    "harus", "masih", "kurang", "sangat", "lagi", "ada", "tidak ada"
}

STOPWORDS_KUSTOM = {
    "sih", "sihh", "deh", "dech", "dehh", "dong", "donk", "nih", "tuh", "lah", "lh",
    "kok", "ko", "kan", "si", "eh", "ah", "ih", "uh", "woy", "woi", "hai", "halo",
    "hi", "loh", "lho", "yah", "ye", "gitu", "gini", "yaa", "ya", "oh", "nya",
    "ny", "ni", "tu", "kak", "min", "gan", "sis", "bro", "guys", "wkwk", "hehe",
    "aduh", "haduh", "hadeuh", "hadeh", "doang", "doank", "aja", "saja", "sok",
    "mohon", "tolong", "tlong", "plis", "kalau", "jadi", "buat", "sama", "mau",
    "sebelum", "pengalaman", "tertera",
    "sana", "disana",
    "pun", "kah", "tah", "nah", "btw", "you", "please", "dear", "amin", "hm",
}


# Kata dasar domain & kata yang sering dipotong salah oleh stemmer Sastrawi
KATA_DASAR_DOMAIN = {
    "cod", "shopee", "seller", "penjual", "voucher", "promo", "apk", "aplikasi",
    "fitur", "ekspedisi", "expedisi", "kurir", "ongkir", "game", "akun", "produk",
    "paket", "barang", "toko", "saldo", "koin", "cashback", "paylater", "shopeepay",
    "perhatian", "pesanan", "selamat", "malam", "mohon", "semoga", "kecamatan",
    "pengiriman", "pembayaran", "penanganan", "layanan", "kecewa", "terima kasih",
}

# Kata yang TIDAK boleh di-stem (stemmer Sastrawi merusak bentuknya)
KATA_TIDAK_DISTEM = {
    "perhatian", "pesanan", "selamat", "malam", "mohon", "semoga", "kecamatan",
    "pengiriman", "pembayaran", "penanganan", "layanan", "terima", "kasih",
    "cod", "shopee", "seller", "penjual", "pembeli", "shopeepay", "shopeepaylater",
    "voucher", "aplikasi", "ekspedisi", "expedisi", "kurir", "ongkir", "akun",
    "produk", "paket", "barang", "toko", "saldo", "koin", "cashback", "fitur",
    "checkout", "handphone", "whatsapp", "customer", "express", "scannya",
    "datang", "sampai", "tahu", "bagus", "sangat", "tidak", "bisa", "dapat",
}



# ======================================================================
# 2. FUNGSI PREPROCESSING
# ======================================================================
@st.cache_resource(show_spinner="Menyiapkan stemmer Sastrawi...")
def get_nlp():
    """Stemmer, stopword, dan cache stem dibuat sekali saja per sesi server."""
    stop = (set(StopWordRemoverFactory().get_stop_words()) | STOPWORDS_KUSTOM) - KATA_DIPERTAHANKAN
    return {"stemmer": StemmerFactory().create_stemmer(), "stop": stop, "cache": {}}


def cleaning_teks(teks):
    """Tahap 1: hapus HTML, URL, mention/hashtag, emoji, angka, simbol, kata ulang '2', huruf berulang."""
    t = str(teks)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = emoji.replace_emoji(t, replace=" ")
    t = re.sub(r"\b([A-Za-z]+)2\b", r"\1 \1", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^A-Za-z\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def case_folding(teks):
    """Tahap 2: huruf kecil."""
    return str(teks).lower().strip()


def normalisasi_slang(teks):
    """Tahap 3: normalisasi slang dan lepas akhiran '-nya' pada kata domain."""
    hasil = []
    for kata in str(teks).split():
        if kata.endswith("nya") and kata not in KAMUS_SLANG and kata[:-3] in KATA_DASAR_DOMAIN:
            kata = kata[:-3]
        hasil.append(KAMUS_SLANG.get(kata, kata))
    return " ".join(" ".join(hasil).split())


def tokenisasi_teks(teks):
    """Tahap 4: tokenisasi huruf a-z."""
    return re.findall(r"[a-z]+", str(teks))


def hapus_stopwords(tokens):
    """Tahap 5: hapus stopword kecuali negasi dan kontras."""
    stop = get_nlp()["stop"]
    return [k for k in tokens if k not in stop and len(k) > 1]


def stemming_tokens(tokens):
    """Tahap 6: stemming Sastrawi kecuali kata pada KATA_TIDAK_DISTEM."""
    nlp = get_nlp()
    hasil = []
    for k in tokens:
        if k in KATA_TIDAK_DISTEM:
            hasil.append(k)
            continue
        if k not in nlp["cache"]:
            nlp["cache"][k] = nlp["stemmer"].stem(k)
        hasil.append(nlp["cache"][k])
    return hasil


def preprocess_text(teks, stemming=True):
    """Pipeline lengkap: cleaning, case folding, slang, tokenizing, stopword, stemming."""
    t = case_folding(cleaning_teks(teks))
    tokens = hapus_stopwords(tokenisasi_teks(normalisasi_slang(t)))
    if stemming:
        tokens = stemming_tokens(tokens)
    return " ".join(tokens)


def map_rating_to_sentiment(rating):
    if rating < 3:
        return "Negatif"
    if rating == 3:
        return "Netral"
    return "Positif"


# ======================================================================
# 3. DATA, AUDIT, PELATIHAN, EVALUASI (semua di-cache)
# ======================================================================
def ambil_data_mentah():
    """Baca CSV dari folder aplikasi; jika tidak ada, minta unggahan."""
    for nama in NAMA_CSV:
        p = BASE / nama
        if p.exists():
            return baca_csv(str(p), p.stat().st_mtime)
    st.title("Dashboard Sentimen COD Shopee")
    st.warning(f"File {NAMA_CSV[0]} tidak ditemukan di folder aplikasi. "
               "Letakkan file di folder yang sama dengan app.py, atau unggah di bawah ini.")
    up = st.file_uploader("Unggah CSV ulasan mentah (kolom userName, score, at, content)", type=["csv"])
    if up is None:
        st.stop()
    return pd.read_csv(up)


@st.cache_data(show_spinner=False)
def baca_csv(path_str, mtime):
    return pd.read_csv(path_str)


def normalisasi_kolom(df_raw):
    df = df_raw.rename(columns={"userName": "Nama", "score": "Rating", "at": "Tanggal",
                                "content": "Komentar"}).copy()
    kurang = {"Rating", "Komentar"} - set(df.columns)
    if kurang:
        st.error(f"Kolom wajib tidak ditemukan: {sorted(kurang)}. Gunakan kolom score dan content.")
        st.stop()
    if "Tanggal" in df.columns:
        df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def audit_data(df_raw):
    """Pemeriksaan kualitas data mentah."""
    df = normalisasi_kolom(df_raw)
    kom = df["Komentar"].astype(str)
    a = {
        "baris": len(df),
        "kolom": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "dup_baris": int(df.duplicated().sum()),
        "dup_komentar": int(df["Komentar"].duplicated().sum()),
        "kosong": int(kom.str.strip().eq("").sum()),
        "url_mention": int(kom.str.contains(r"http|www\.|@\w+").sum()),
        "enter_tab": int(kom.str.contains(r"[\n\t\r]").sum()),
        "emoji": int(kom.apply(lambda s: emoji.emoji_count(s) > 0).sum()),
        "rating_tidak_valid": int((~df["Rating"].isin([1, 2, 3, 4, 5])).sum()),
        "tanggal_tidak_valid": int(df["Tanggal"].isna().sum()) if "Tanggal" in df.columns else 0,
        "rating_counts": {int(k): int(v) for k, v in df["Rating"].value_counts().sort_index().items()},
    }
    if "Tanggal" in df.columns:
        a["per_tahun"] = {int(k): int(v) for k, v in
                          df["Tanggal"].dt.year.value_counts().sort_index().items()}
    a["kata"] = kom.str.split().str.len().describe().round(1).to_dict()
    return a


def tanda_tangan(df_biner):
    """Hash data + kamus. Jika data atau kamus berubah, file cache preprocessing dibuat ulang."""
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df_biner[["Komentar"]], index=False).values.tobytes())
    for nama in (KAMUS_SLANG, KATA_DIPERTAHANKAN, STOPWORDS_KUSTOM, KATA_DASAR_DOMAIN, KATA_TIDAK_DISTEM):
        h.update(repr(sorted(nama.items()) if isinstance(nama, dict) else sorted(nama)).encode())
    h.update(b"prepro-v1")
    return h.hexdigest()[:12]


@st.cache_data(show_spinner="Memproses teks ulasan. Pertama kali sekitar 4 menit (stemming Sastrawi), "
                            "hasilnya disimpan ke file cache sehingga selanjutnya cepat...")
def siapkan_data(df_raw):
    """Pembersihan, pelabelan biner, dan preprocessing seluruh ulasan."""
    df = normalisasi_kolom(df_raw)
    n_awal = len(df)
    df["Komentar"] = df["Komentar"].replace(r"^\s*$", np.nan, regex=True)
    df = df.dropna(subset=["Komentar"]).drop_duplicates(subset=["Komentar"]).reset_index(drop=True)

    df["Sentiment"] = df["Rating"].apply(map_rating_to_sentiment)
    n_netral = int((df["Sentiment"] == "Netral").sum())

    df_bin = df[df["Sentiment"].isin(["Positif", "Negatif"])].copy().reset_index(drop=True)
    df_bin["Label"] = df_bin["Sentiment"].map({"Negatif": 0, "Positif": 1})

    # Stemming Sastrawi lambat, jadi hasil preprocessing disimpan ke satu file CSV di folder aplikasi.
    file_cache = BASE / f"cache_preprocessing_{tanda_tangan(df_bin)}.csv"
    kata = None
    if file_cache.exists():
        try:
            baca = pd.read_csv(file_cache)["Kata_Bersih"].fillna("")
            if len(baca) == len(df_bin):
                kata = baca.values
        except Exception:
            kata = None
    if kata is None:
        kata = df_bin["Komentar"].astype(str).apply(preprocess_text).values
        try:
            pd.DataFrame({"Kata_Bersih": kata}).to_csv(file_cache, index=False)
        except OSError:
            pass  # folder tidak bisa ditulis: lanjut tanpa cache file
    df_bin["Kata_Bersih"] = kata

    n_kosong = int((df_bin["Kata_Bersih"].str.strip() == "").sum())
    df_bin = df_bin[df_bin["Kata_Bersih"].str.strip() != ""]
    n_dup = int(df_bin.duplicated(subset=["Kata_Bersih"]).sum())
    df_bin = df_bin.drop_duplicates(subset=["Kata_Bersih"]).reset_index(drop=True)

    meta = {"n_awal": n_awal, "n_setelah_bersih": len(df), "n_netral": n_netral,
            "n_kosong_setelah_prepro": n_kosong, "n_dup_setelah_prepro": n_dup,
            "n_biner": len(df_bin)}
    kolom = [c for c in ["Tanggal", "Rating", "Komentar", "Kata_Bersih", "Sentiment", "Label"]
             if c in df_bin.columns]
    return df_bin[kolom], meta


def evaluasi(models, tfidf, df_test):
    X = tfidf.transform(df_test["Kata_Bersih"].astype(str))
    y = df_test["Label"].astype(int).values
    rows, preds, probs = [], {}, {}
    for nama, m in models.items():
        p, pr = m.predict(X), m.predict_proba(X)[:, 1]
        preds[nama], probs[nama] = p, pr
        rows.append({
            "Model": nama,
            "Accuracy": accuracy_score(y, p),
            "Precision macro": precision_score(y, p, average="macro", zero_division=0),
            "Recall macro": recall_score(y, p, average="macro", zero_division=0),
            "F1 macro": f1_score(y, p, average="macro", zero_division=0),
        })
    res = pd.DataFrame(rows).round(4)
    best = res.sort_values(["F1 macro", "Accuracy"], ascending=False).iloc[0]["Model"]
    return {"result": res, "preds": preds, "probs": probs, "y_test": y, "best_name": best}


@st.cache_resource(show_spinner="Melatih model (TF-IDF, GridSearchCV 5-fold)...")
def latih_model(df_bin):
    """Split 80:20 stratified SEBELUM TF-IDF; TF-IDF dan model hanya di-fit pada data latih."""
    X, y = df_bin["Kata_Bersih"], df_bin["Label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    kol = ["Komentar", "Kata_Bersih", "Sentiment", "Label"]
    df_train, df_test = df_bin.loc[X_tr.index, kol], df_bin.loc[X_te.index, kol]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    Xtr = tfidf.fit_transform(X_tr)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = GridSearchCV(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
                      {"C": [0.5, 1, 2, 5, 10]}, scoring="f1_macro", cv=skf, n_jobs=-1).fit(Xtr, y_tr)
    nb = GridSearchCV(MultinomialNB(), {"alpha": [0.1, 0.3, 0.5, 1.0]},
                      scoring="f1_macro", cv=skf, n_jobs=-1).fit(Xtr, y_tr)
    models = {"Logistic Regression": lr.best_estimator_, "Multinomial Naive Bayes": nb.best_estimator_}

    ev = evaluasi(models, tfidf, df_test)
    ev["result"].insert(1, "Best params", [str(lr.best_params_), str(nb.best_params_)])
    ev["result"].insert(2, "CV F1 macro (5-fold)", [round(lr.best_score_, 4), round(nb.best_score_, 4)])
    return {"tfidf": tfidf, "models": models, "df_train": df_train, "df_test": df_test, "ev": ev,
            "n_fitur": len(tfidf.get_feature_names_out())}


def mcnemar(p_a, p_b, y):
    a_b = int(((p_a == y) & (p_b != y)).sum())
    b_a = int(((p_a != y) & (p_b == y)).sum())
    n = a_b + b_a
    return a_b, b_a, float(binomtest(a_b, n, 0.5).pvalue) if n else 1.0


# ----------------------------------------------------------------------
# Error analysis
# ----------------------------------------------------------------------
NEG_WORDS = {"tidak", "bukan", "belum", "tanpa", "jangan", "kecewa", "buruk", "parah", "lambat",
             "mahal", "susah", "gagal", "bohong", "tipu", "kesal", "jelek", "lemot", "tolak",
             "blokir", "suruh", "salah", "aneh", "ribet", "kacau", "rusak"}
POS_WORDS = {"bagus", "baik", "cepat", "mudah", "mantap", "suka", "puas", "senang", "membantu",
             "aman", "lancar", "terimakasih", "oke", "nyaman", "keren", "mantul",
             "recommended", "muas", "alhamdulillah"}
KONTRAS = {"tapi", "tetapi", "namun", "padahal", "cuma", "walau", "meski", "sayang",
           "bagusnya", "jeleknya", "kelebihan", "kekurangan"}
KATA_NEGASI = {"tidak", "bukan", "belum", "tanpa", "jangan", "kurang", "bohong", "tipu", "kesal"}


def _kategori(row):
    toks = str(row["Kata_Bersih"]).split()
    s = set(toks)
    pos, neg = len(s & POS_WORDS) > 0, len(s & NEG_WORDS) > 0
    noise = (row["Label"] == 1 and neg and not pos) or (row["Label"] == 0 and pos and not neg)
    return pd.Series({
        "ada_negasi": bool(s & KATA_NEGASI), "ada_kontras": bool(s & KONTRAS),
        "campuran_pos_neg": pos and neg, "teks_pendek": len(toks) <= 4,
        "indikasi_label_noise": bool(noise), "confidence_tinggi": bool(row["confidence"] >= 0.80),
    })


def tabel_error(df_test, y_pred, y_prob):
    out = df_test.copy().reset_index(drop=True)
    out["pred_label"] = np.asarray(y_pred)
    out["pred_sentiment"] = out["pred_label"].map(LABEL_MAP)
    out["prob_positif"] = np.round(np.asarray(y_prob), 6)
    out["confidence"] = np.where(out["pred_label"] == 1, out["prob_positif"], 1 - out["prob_positif"])
    out["correct"] = (out["pred_label"].values == out["Label"].values).astype(int)
    salah = out[out["correct"] == 0].copy()
    if not salah.empty:
        salah = pd.concat([salah, salah.apply(_kategori, axis=1)], axis=1)
    return out, salah


def ringkasan_error(salah):
    kolom = {"ada_negasi": "Mengandung negasi", "ada_kontras": "Kalimat kontras",
             "campuran_pos_neg": "Campuran kata positif dan negatif",
             "teks_pendek": "Teks pendek (4 kata atau kurang)",
             "indikasi_label_noise": "Indikasi label noise",
             "confidence_tinggi": "Confidence tinggi (0.80 atau lebih)"}
    df = pd.DataFrame({"kategori": list(kolom.values()), "jumlah": [int(salah[k].sum()) for k in kolom]})
    df["persen_dari_error"] = (df["jumlah"] / len(salah) * 100).round(1)
    return df


# ----------------------------------------------------------------------
# Bantuan tampilan
# ----------------------------------------------------------------------
def kata_teratas(series, n):
    c = Counter(w for s in series.dropna().astype(str) for w in s.split())
    return pd.DataFrame(c.most_common(n), columns=["Kata", "Frekuensi"])


def bigram_teratas(series, n):
    c = Counter()
    for s in series.dropna().astype(str):
        t = s.split()
        c.update(" ".join(t[i:i + 2]) for i in range(len(t) - 1))
    return pd.DataFrame(c.most_common(n), columns=["Bigram", "Frekuensi"])


def bar_horizontal(df, x, y, warna, judul):
    fig = px.bar(df.iloc[::-1], x=x, y=y, orientation="h", title=judul)
    fig.update_traces(marker_color=warna)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=50, b=10), yaxis_title=None)
    return fig


def kontribusi_fitur(model, tfidf, vektor, n=8):
    nama = tfidf.get_feature_names_out()
    w = model.coef_[0] if hasattr(model, "coef_") else model.feature_log_prob_[1] - model.feature_log_prob_[0]
    baris = vektor.tocoo()
    skor = sorted(((nama[j], float(v * w[j])) for j, v in zip(baris.col, baris.data)), key=lambda x: x[1])
    return [(k, s) for k, s in reversed(skor) if s > 0][:n], [(k, s) for k, s in skor if s < 0][:n]


def angka(n):
    return f"{n:,}".replace(",", ".")


# ======================================================================
# 4. HALAMAN
# ======================================================================
def halaman_ringkasan(D):
    st.title("Analisis Sentimen Ulasan Shopee tentang Layanan COD")
    st.caption("TF-IDF (unigram + bigram) dengan perbandingan Multinomial Naive Bayes dan Logistic Regression")

    df, meta, ev = D["df_bin"], D["meta"], D["M"]["ev"]
    res, best = ev["result"].set_index("Model"), ev["best_name"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ulasan dipakai (biner)", angka(len(df)))
    c2.metric("Positif / Negatif", f"{int((df['Sentiment'] == 'Positif').sum())} / "
                                  f"{int((df['Sentiment'] == 'Negatif').sum())}")
    c3.metric("Model terbaik", best)
    c4.metric("F1 macro (data uji)", f"{res.loc[best, 'F1 macro']:.4f}")
    st.caption(f"Data mentah: {meta['n_awal']} ulasan. Ulasan netral (rating 3) dibuang: {meta['n_netral']}. "
               f"Data latih: {len(D['M']['df_train'])}, data uji: {len(D['M']['df_test'])}, "
               f"jumlah fitur TF-IDF: {angka(D['M']['n_fitur'])}.")

    st.divider()
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Latar belakang")
        st.write("Fitur Cash on Delivery (COD) penting bagi pengguna yang belum memiliki rekening bank "
                 "atau dompet digital. Pada ulasan aplikasi Shopee, banyak keluhan terkait COD yang "
                 "tiba-tiba tidak tersedia, kendala pengiriman, serta biaya dan aturan yang membingungkan. "
                 "Karena ribuan ulasan tidak mungkin dibaca satu per satu, dibutuhkan klasifikasi sentimen "
                 "otomatis agar isu penting dapat dipantau lebih cepat.")
        st.subheader("Target pengguna")
        st.markdown("- Tim produk dan operasional Shopee sebagai pemilik fitur COD\n"
                    "- Tim customer experience dan support\n"
                    "- Analis data dan bisnis untuk pelaporan sentimen")
    with kanan:
        st.subheader("Alur pipeline")
        st.markdown("1. **Audit dan pembersihan data**: missing value, duplikat, teks kosong\n"
                    "2. **Pelabelan** dari rating: 1-2 negatif, 4-5 positif, rating 3 dibuang\n"
                    "3. **Preprocessing**: cleaning, case folding, normalisasi slang, tokenizing, "
                    "stopword removal (negasi dipertahankan), stemming Sastrawi\n"
                    "4. **Split** 80:20 stratified sebelum ekstraksi fitur (tanpa data leakage)\n"
                    "5. **TF-IDF** unigram dan bigram, `min_df=2`, di-fit pada data latih saja\n"
                    "6. **Pelatihan** GridSearchCV 5-fold, skor macro F1\n"
                    "7. **Evaluasi** pada data uji yang sama, uji McNemar, dan error analysis")

    st.subheader("Perbandingan singkat model")
    long = ev["result"].melt(id_vars="Model", value_vars=["Accuracy", "Precision macro", "Recall macro", "F1 macro"],
                             var_name="Metrik", value_name="Skor")
    fig = px.bar(long, x="Metrik", y="Skor", color="Model", barmode="group", text_auto=".3f")
    fig.update_yaxes(range=[0.5, 1.0])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig)

    a, b = list(ev["preds"].keys())
    _, _, p = mcnemar(ev["preds"][a], ev["preds"][b], ev["y_test"])
    if p >= 0.05:
        st.info(f"Uji McNemar menghasilkan p-value {p:.4f}. Perbedaan prediksi kedua model tidak signifikan "
                f"secara statistik, sehingga {best} dipilih sebagai pilihan praktis berdasarkan F1 macro "
                "tertinggi, bukan karena terbukti jauh lebih unggul.")
    else:
        st.info(f"Uji McNemar menghasilkan p-value {p:.4f}. Perbedaan kedua model signifikan pada alpha 0.05.")


def halaman_data(D):
    st.title("Kualitas dan Eksplorasi Data")
    df, A, meta, M = D["df_bin"], D["audit"], D["meta"], D["M"]
    df_train = M["df_train"]
    tab0, tab1, tab2, tab3, tab4 = st.tabs(
        ["Kualitas Data", "Distribusi", "Kata dan N-Gram", "Word Cloud", "Data"])

    with tab0:
        st.subheader("Hasil audit data mentah")
        cek = [
            ("Jumlah baris dan kolom", f"{A['baris']} baris, {A['kolom']} kolom", "Info"),
            ("Missing value", A["missing"], "Bersih" if A["missing"] == 0 else "Perlu dibersihkan"),
            ("Baris duplikat", A["dup_baris"], "Bersih" if A["dup_baris"] == 0 else "Perlu dibersihkan"),
            ("Komentar duplikat", A["dup_komentar"], "Bersih" if A["dup_komentar"] == 0 else "Perlu dibersihkan"),
            ("Teks kosong atau spasi saja", A["kosong"], "Bersih" if A["kosong"] == 0 else "Perlu dibersihkan"),
            ("Mengandung URL atau mention", A["url_mention"], "Bersih" if A["url_mention"] == 0 else "Perlu dibersihkan"),
            ("Mengandung enter atau tab", A["enter_tab"], "Bersih" if A["enter_tab"] == 0 else "Perlu dibersihkan"),
            ("Rating di luar 1-5", A["rating_tidak_valid"], "Bersih" if A["rating_tidak_valid"] == 0 else "Perlu dibersihkan"),
            ("Tanggal tidak valid", A["tanggal_tidak_valid"], "Bersih" if A["tanggal_tidak_valid"] == 0 else "Perlu dibersihkan"),
            ("Komentar mengandung emoji", A["emoji"], "Ditangani preprocessing" if A["emoji"] else "Bersih"),
        ]
        st.dataframe(pd.DataFrame(cek, columns=["Pemeriksaan", "Hasil", "Status"]).astype(str).set_index("Pemeriksaan"))
        struktur_bersih = all(A[k] == 0 for k in ["missing", "dup_baris", "dup_komentar", "kosong",
                                                  "url_mention", "enter_tab", "rating_tidak_valid",
                                                  "tanggal_tidak_valid"])
        if struktur_bersih:
            st.success("Struktur data sudah bersih: tidak ada missing value, duplikat, teks kosong, URL, "
                       "atau nilai rating dan tanggal yang tidak valid. Tidak ada baris yang perlu dibuang.")
        else:
            st.warning("Ada masalah struktur data. Baris kosong dan duplikat dibuang otomatis oleh pipeline.")
        st.info(f"Teks ulasan tetap bersifat mentah: {A['emoji']} komentar mengandung emoji, serta banyak "
                "slang, singkatan, dan typo. Hal ini ditangani oleh tahap preprocessing (cleaning, "
                "normalisasi slang, stopword, stemming), bukan oleh pembersihan data.")
        st.write(f"Setelah rating 3 dibuang ({meta['n_netral']} ulasan) dan preprocessing selesai, tersisa "
                 f"{meta['n_biner']} ulasan. Teks kosong setelah preprocessing: {meta['n_kosong_setelah_prepro']}. "
                 f"Duplikat setelah preprocessing: {meta['n_dup_setelah_prepro']}.")

    with tab1:
        c1, c2 = st.columns(2)
        dist = df["Sentiment"].value_counts().reindex(["Positif", "Negatif"]).reset_index()
        dist.columns = ["Sentimen", "Jumlah"]
        dist["Persen"] = (dist["Jumlah"] / dist["Jumlah"].sum() * 100).round(2)
        fig = px.bar(dist, x="Sentimen", y="Jumlah", color="Sentimen", color_discrete_map=WARNA,
                     text=dist.apply(lambda r: f"{r['Jumlah']} ({r['Persen']}%)", axis=1),
                     title="Distribusi kelas sentimen (biner)")
        fig.update_layout(showlegend=False, height=380)
        c1.plotly_chart(fig)

        rc = A["rating_counts"]
        r = pd.DataFrame({"Rating": list(rc.keys()), "Jumlah": list(rc.values())})
        r["Kelompok"] = r["Rating"].map(lambda x: "Negatif" if x < 3 else ("Netral" if x == 3 else "Positif"))
        fig = px.bar(r, x="Rating", y="Jumlah", color="Kelompok", color_discrete_map=WARNA,
                     text="Jumlah", title="Distribusi rating asli (1-5)")
        fig.update_layout(height=380)
        c2.plotly_chart(fig)

        if "Tanggal" in df.columns:
            tmp = df.copy()
            tmp["Tahun"] = pd.to_datetime(tmp["Tanggal"]).dt.year
            per = tmp.groupby(["Tahun", "Sentiment"]).size().reset_index(name="Jumlah")
            fig = px.bar(per, x="Tahun", y="Jumlah", color="Sentiment", color_discrete_map=WARNA,
                         barmode="stack", title="Sebaran ulasan per tahun")
            fig.update_layout(height=340)
            st.plotly_chart(fig)
            st.caption("Mayoritas data berasal dari tahun 2023, sehingga model dapat condong ke pola "
                       "bahasa periode tersebut.")

        tmp = df.copy()
        tmp["Jumlah kata (asli)"] = tmp["Komentar"].astype(str).str.split().str.len()
        fig = px.histogram(tmp, x="Jumlah kata (asli)", color="Sentiment", color_discrete_map=WARNA,
                           barmode="overlay", opacity=0.65, nbins=30, title="Panjang ulasan per kelas")
        fig.update_layout(height=340)
        st.plotly_chart(fig)
        st.dataframe(tmp.groupby("Sentiment")["Jumlah kata (asli)"].describe().round(1))

    with tab2:
        n = st.slider("Jumlah kata ditampilkan", 5, 30, 12)
        c1, c2 = st.columns(2)
        c1.plotly_chart(bar_horizontal(kata_teratas(df_train.loc[df_train["Label"] == 1, "Kata_Bersih"], n),
                                       "Frekuensi", "Kata", WARNA["Positif"], "Kata teratas - Positif"))
        c2.plotly_chart(bar_horizontal(kata_teratas(df_train.loc[df_train["Label"] == 0, "Kata_Bersih"], n),
                                       "Frekuensi", "Kata", WARNA["Negatif"], "Kata teratas - Negatif"))
        st.subheader("Bigram teratas")
        c3, c4 = st.columns(2)
        c3.plotly_chart(bar_horizontal(bigram_teratas(df_train.loc[df_train["Label"] == 1, "Kata_Bersih"], n),
                                       "Frekuensi", "Bigram", WARNA["Positif"], "Bigram teratas - Positif"))
        c4.plotly_chart(bar_horizontal(bigram_teratas(df_train.loc[df_train["Label"] == 0, "Kata_Bersih"], n),
                                       "Frekuensi", "Bigram", WARNA["Negatif"], "Bigram teratas - Negatif"))
        st.caption("Perhitungan memakai data latih setelah preprocessing.")

    with tab3:
        c1, c2 = st.columns(2)
        for kol, label, cmap, lab in [(c1, "Positif", "Greens", 1), (c2, "Negatif", "Reds", 0)]:
            frek = Counter(w for s in df_train.loc[df_train["Label"] == lab, "Kata_Bersih"].dropna().astype(str)
                           for w in s.split())
            wc = WordCloud(width=700, height=420, background_color="white", colormap=cmap,
                           max_words=80, random_state=SEED).generate_from_frequencies(dict(frek))
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(f"Word Cloud - {label}")
            kol.pyplot(fig)
            plt.close(fig)

    with tab4:
        c1, c2 = st.columns([1, 2])
        pilih = c1.multiselect("Sentimen", ["Positif", "Negatif"], default=["Positif", "Negatif"])
        cari = c2.text_input("Cari kata pada komentar")
        tampil = df[df["Sentiment"].isin(pilih)]
        if cari:
            tampil = tampil[tampil["Komentar"].astype(str).str.contains(cari, case=False, na=False)]
        st.write(f"{len(tampil)} baris")
        st.dataframe(tampil, height=420)


def halaman_preprocessing(D):
    st.title("Demonstrasi Preprocessing")
    df = D["df_bin"]
    teks = st.text_area(
        "Teks ulasan",
        value="Aplikasi nya memang bagus ,tapi kalau misalnya seler tidak mengantar kerumah terus "
              "dikembalikan lagi ke penjual kadang kecewa. Truss mau beli lagi eh taunya dah gak bisa cod",
        height=110)
    if teks.strip():
        t1 = cleaning_teks(teks)
        t2 = case_folding(t1)
        t3 = normalisasi_slang(t2)
        t4 = tokenisasi_teks(t3)
        t5 = hapus_stopwords(t4)
        t6 = stemming_tokens(t5)
        st.table(pd.DataFrame({
            "Tahap": ["0. Teks asli", "1. Cleaning", "2. Case folding", "3. Normalisasi slang",
                      "4. Tokenizing", "5. Stopword removal", "6. Stemming (hasil akhir)"],
            "Hasil": [teks, t1, t2, t3, str(t4), str(t5), " ".join(t6)]}).set_index("Tahap"))

    st.subheader("Dampak preprocessing pada seluruh data")
    sebelum = set(w for t in df["Komentar"].astype(str).str.lower() for w in t.split())
    sesudah = set(w for t in df["Kata_Bersih"].astype(str) for w in t.split())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rata-rata kata sebelum", f"{df['Komentar'].astype(str).str.split().str.len().mean():.1f}")
    c2.metric("Rata-rata kata sesudah", f"{df['Kata_Bersih'].astype(str).str.split().str.len().mean():.1f}")
    c3.metric("Vocabulary sebelum", angka(len(sebelum)))
    c4.metric("Vocabulary sesudah", angka(len(sesudah)))
    st.caption("Kata negasi dan kontras seperti tidak, bukan, belum, tanpa, jangan, kurang, tapi, dan namun "
               "sengaja dipertahankan pada tahap stopword removal karena dapat membalik polaritas kalimat.")
    with st.expander("Contoh hasil preprocessing pada data"):
        st.dataframe(df[["Komentar", "Kata_Bersih", "Sentiment"]].head(15))


def halaman_evaluasi(D):
    st.title("Evaluasi Model")
    ev = D["M"]["ev"]
    y, best = ev["y_test"], ev["best_name"]

    st.subheader("Perbandingan pada data uji")
    st.dataframe(ev["result"].set_index("Model"))
    st.success(f"Model terbaik berdasarkan F1 macro pada data uji: {best}")

    st.subheader("Confusion matrix")
    for kol, (nama, p) in zip(st.columns(2), ev["preds"].items()):
        fig = px.imshow(confusion_matrix(y, p, labels=[0, 1]), text_auto=True,
                        x=["Negatif", "Positif"], y=["Negatif", "Positif"],
                        color_continuous_scale="Blues", title=nama)
        fig.update_layout(xaxis_title="Prediksi", yaxis_title="Aktual", height=360, coloraxis_showscale=False)
        kol.plotly_chart(fig)

    st.subheader("Classification report")
    for kol, (nama, p) in zip(st.columns(2), ev["preds"].items()):
        rep = pd.DataFrame(classification_report(y, p, target_names=["Negatif", "Positif"],
                                                 output_dict=True, zero_division=0)).T.round(4)
        kol.markdown(f"**{nama}**")
        kol.dataframe(rep)

    st.subheader("Uji McNemar")
    a, b = list(ev["preds"].keys())
    ab, ba, p = mcnemar(ev["preds"][a], ev["preds"][b], y)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{a} benar, {b} salah", ab)
    c2.metric(f"{a} salah, {b} benar", ba)
    c3.metric("p-value", f"{p:.4f}")
    st.write("Perbedaan prediksi kedua model tidak signifikan pada alpha 0.05. Selisih performa sebaiknya "
             "dibaca sebagai selisih kecil, bukan keunggulan mutlak." if p >= 0.05 else
             "Perbedaan prediksi kedua model signifikan pada alpha 0.05.")


def halaman_error(D):
    st.title("Error Analysis")
    M = D["M"]
    ev = M["ev"]
    nama = st.selectbox("Model", list(ev["preds"].keys()), index=list(ev["preds"].keys()).index(ev["best_name"]))
    tabel, salah = tabel_error(M["df_test"], ev["preds"][nama], ev["probs"][nama])
    n, n_salah = len(tabel), len(salah)
    if not n_salah:
        st.success("Tidak ada kesalahan prediksi pada data uji.")
        return
    fp = int(((salah["Label"] == 0) & (salah["pred_label"] == 1)).sum())
    fn = int(((salah["Label"] == 1) & (salah["pred_label"] == 0)).sum())
    noise = int(salah["indikasi_label_noise"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Salah prediksi", f"{n_salah} dari {n}", f"{n_salah / n * 100:.2f}%", delta_color="off")
    c2.metric("False Positive", fp, help="Aktual Negatif, diprediksi Positif")
    c3.metric("False Negative", fn, help="Aktual Positif, diprediksi Negatif")
    c4.metric("Indikasi label noise", noise, f"{noise / n_salah * 100:.1f}% dari error", delta_color="off")

    st.subheader("Ringkasan penyebab error")
    ringkas = ringkasan_error(salah)
    fig = px.bar(ringkas.iloc[::-1], x="persen_dari_error", y="kategori", orientation="h", text="jumlah",
                 labels={"persen_dari_error": "Persen dari total error (%)", "kategori": ""})
    fig.update_traces(marker_color="#6b7b8c")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    st.caption("Kategori ditentukan secara heuristik dan satu ulasan dapat masuk ke beberapa kategori. "
               "Indikasi label noise berarti isi teks tampak tidak selaras dengan label yang diturunkan dari "
               "rating, sehingga angka error perlu dibaca sebagai batas atas kesalahan model.")

    st.subheader("Daftar salah prediksi")
    c1, c2, c3 = st.columns(3)
    jenis = c1.selectbox("Jenis error", ["Semua", "False Positive", "False Negative"])
    filt = c2.multiselect("Hanya yang", ["Mengandung negasi", "Kalimat kontras", "Indikasi label noise",
                                          "Confidence tinggi"])
    urut = c3.selectbox("Urutkan", ["Confidence tertinggi", "Confidence terendah"])
    d = salah.copy()
    if jenis == "False Positive":
        d = d[(d["Label"] == 0) & (d["pred_label"] == 1)]
    elif jenis == "False Negative":
        d = d[(d["Label"] == 1) & (d["pred_label"] == 0)]
    peta = {"Mengandung negasi": "ada_negasi", "Kalimat kontras": "ada_kontras",
            "Indikasi label noise": "indikasi_label_noise", "Confidence tinggi": "confidence_tinggi"}
    for f in filt:
        d = d[d[peta[f]]]
    d = d.sort_values("confidence", ascending=(urut == "Confidence terendah"))
    st.write(f"{len(d)} ulasan")
    st.dataframe(d[["Komentar", "Sentiment", "pred_sentiment", "confidence", "ada_negasi", "ada_kontras",
                    "indikasi_label_noise"]].rename(columns={
        "Sentiment": "Label", "pred_sentiment": "Prediksi", "confidence": "Confidence", "ada_negasi": "Negasi",
        "ada_kontras": "Kontras", "indikasi_label_noise": "Label noise"}), height=420)
    st.download_button("Unduh daftar error (CSV)", d.to_csv(index=False).encode("utf-8"),
                       file_name="error_analysis.csv", mime="text/csv")


def halaman_prediksi(D):
    st.title("Prediksi Sentimen")
    M = D["M"]
    tfidf, models, best = M["tfidf"], M["models"], M["ev"]["best_name"]
    nama_list = list(models.keys())
    tab1, tab2 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            nama = st.selectbox("Model", nama_list, index=nama_list.index(best), key="m_single")
            contoh = st.selectbox("Contoh teks", list(CONTOH_TEKS.keys()))
            teks = st.text_area("Teks ulasan", value=CONTOH_TEKS[contoh], height=140,
                                placeholder="Tulis atau tempel ulasan di sini")
            jalan = st.button("Prediksi", type="primary")
        if jalan and not teks.strip():
            c2.warning("Teks ulasan masih kosong.")
        if jalan and teks.strip():
            model = models[nama]
            bersih = preprocess_text(teks)
            vektor = tfidf.transform([bersih])
            prob = model.predict_proba(vektor)[0]
            pred = int(model.predict(vektor)[0])
            with c2:
                st.markdown(f"### Prediksi: :{'green' if pred == 1 else 'red'}[{LABEL_MAP[pred]}]")
                m1, m2, m3 = st.columns(3)
                m1.metric("Prob. Negatif", f"{prob[0]:.4f}")
                m2.metric("Prob. Positif", f"{prob[1]:.4f}")
                m3.metric("Confidence", f"{max(prob):.4f}")
                fig = px.bar(x=[prob[0], prob[1]], y=["Negatif", "Positif"], orientation="h",
                             color=["Negatif", "Positif"], color_discrete_map=WARNA, range_x=[0, 1])
                fig.update_layout(height=170, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis_title="Probabilitas", yaxis_title=None)
                st.plotly_chart(fig)
                st.caption("Teks setelah preprocessing")
                st.code(bersih if bersih else "(kosong, tidak ada fitur yang dikenali)", language=None)
            if vektor.nnz == 0:
                st.warning("Tidak ada kata pada teks ini yang dikenali vocabulary model, sehingga prediksi "
                           "hanya mengikuti prior kelas dan tidak dapat diandalkan.")
            else:
                st.subheader("Fitur yang paling memengaruhi prediksi")
                pos, neg = kontribusi_fitur(model, tfidf, vektor)
                k1, k2 = st.columns(2)
                k1.markdown("**Mendorong ke Positif**")
                k1.dataframe(pd.DataFrame(pos, columns=["Fitur", "Kontribusi"]).round(4))
                k2.markdown("**Mendorong ke Negatif**")
                k2.dataframe(pd.DataFrame(neg, columns=["Fitur", "Kontribusi"]).round(4))
                st.caption("Kontribusi = bobot TF-IDF fitur dikalikan koefisien model "
                           "(selisih log-probabilitas untuk Naive Bayes).")

    with tab2:
        st.write("Unggah file CSV berisi kolom teks ulasan untuk diprediksi sekaligus.")
        nama_b = st.selectbox("Model", nama_list, index=nama_list.index(best), key="m_batch")
        file = st.file_uploader("File CSV", type=["csv"])
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception as e:
                st.error(f"File tidak dapat dibaca: {e}")
                return
            pref = [c for c in ["content", "Komentar", "komentar", "review", "teks", "text"] if c in data.columns]
            kol_teks = st.selectbox("Kolom teks", list(data.columns),
                                    index=list(data.columns).index(pref[0]) if pref else 0)
            st.write(f"{len(data)} baris")
            if st.button("Jalankan prediksi", type="primary"):
                model = models[nama_b]
                bar = st.progress(0.0, text="Memproses...")
                bersih, total = [], len(data)
                for i, t in enumerate(data[kol_teks].fillna("").astype(str), start=1):
                    bersih.append(preprocess_text(t))
                    if i % 25 == 0 or i == total:
                        bar.progress(i / total, text=f"Memproses {i}/{total}")
                bar.empty()
                X = tfidf.transform(bersih)
                prob = model.predict_proba(X)
                out = data.copy()
                out["teks_bersih"] = bersih
                out["prediksi"] = [LABEL_MAP[int(k)] for k in model.predict(X)]
                out["prob_negatif"] = prob[:, 0].round(4)
                out["prob_positif"] = prob[:, 1].round(4)
                out["confidence"] = prob.max(axis=1).round(4)
                ringkas = out["prediksi"].value_counts().reindex(["Positif", "Negatif"]).fillna(0).astype(int)
                c1, c2, c3 = st.columns(3)
                c1.metric("Positif", int(ringkas["Positif"]))
                c2.metric("Negatif", int(ringkas["Negatif"]))
                c3.metric("Rata-rata confidence", f"{out['confidence'].mean():.3f}")
                fig = px.pie(values=ringkas.values, names=ringkas.index, color=ringkas.index,
                             color_discrete_map=WARNA, hole=0.45)
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig)
                st.dataframe(out, height=380)
                st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_prediksi_sentimen.csv", mime="text/csv")


# ======================================================================
# 5. MAIN
# ======================================================================
HALAMAN = {
    "Ringkasan": halaman_ringkasan,
    "Kualitas dan Eksplorasi Data": halaman_data,
    "Preprocessing": halaman_preprocessing,
    "Evaluasi Model": halaman_evaluasi,
    "Error Analysis": halaman_error,
    "Prediksi": halaman_prediksi,
}

with st.sidebar:
    st.header("Navigasi")
    menu = st.radio("Halaman", list(HALAMAN.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("UAS NLP - Kelompok 1")

df_raw = ambil_data_mentah()
audit = audit_data(df_raw)
df_bin, meta = siapkan_data(df_raw)
model_pack = latih_model(df_bin)
HALAMAN[menu]({"df_bin": df_bin, "meta": meta, "audit": audit, "M": model_pack})
