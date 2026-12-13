import hashlib
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import evaluasi_kecocokan as ev
import katalog_bingkai as kb
import virtual_tryon as vt
from fitur_wajah import extract_features
from klasifikasi_wajah import load_model, predict_shape

try:  # kamera langsung (opsional): pip install streamlit-webrtc
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    from kamera_langsung import TryOnProcessor

    ADA_WEBRTC = True
except Exception:
    ADA_WEBRTC = False

# =====================================================================
# Konfigurasi
# =====================================================================
KATALOG = os.environ.get("KATALOG", "katalog/catalog_frames.json")
MODEL = os.environ.get("MODEL", "model_bentuk_wajah.joblib")
MAKS_SISI = 1280
KAMERA_LEBAR, KAMERA_TINGGI = 640, 480  # resolusi kamera langsung; kecil = lebih lancar

# warna hasil: tetap semantik (hijau/kuning/merah) tetapi dibuat hangat agar serasi dengan tema coklat
WARNA = {"Sangat Cocok": "#4F8A5B", "Cukup Cocok": "#C48A2C", "Kurang Cocok": "#B5483A"}
WARNA_STATUS = {"baik": "#4F8A5B", "sedang": "#C48A2C", "buruk": "#B5483A"}
IKON = {"baik": "✓", "sedang": "!", "buruk": "✕"}
GAYA = {
    "square": "Kotak",
    "round": "Bulat",
    "aviator": "Aviator",
    "cat-eye": "Cat-eye",
    "rectangular": "Persegi panjang",
    "wayfarer": "Wayfarer",
}


def pastikan_tema():
    """Buat .streamlit/config.toml (tema terang coklat) bila belum ada; berlaku setelah Streamlit dijalankan ulang."""
    cfg = Path(".streamlit") / "config.toml"
    if cfg.exists():
        return
    try:
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(
            '[theme]\nbase = "light"\nprimaryColor = "#6F4E37"\nbackgroundColor = "#FFFFFF"\n'
            'secondaryBackgroundColor = "#F7F1EA"\ntextColor = "#3E2C21"\n',
            encoding="utf-8",
        )
    except OSError:
        pass


pastikan_tema()

st.set_page_config(
    page_title="FrameFit | Virtual Try-On",
    page_icon=Image.new("RGB", (32, 32), "#6F4E37"),  # kotak coklat polos
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# Tampilan (CSS)
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root{
  color-scheme:light;
  --coklat:#6F4E37; --coklat-tua:#3E2C21; --coklat-muda:#A67B5B; --karamel:#C9A27E;
  --pasir:#EADFD2; --krem:#F7F1EA; --putih:#FFFFFF; --redup:#7A6757;
  --radius:8px;
}

html, body, .stApp, button, input, textarea, select{font-family:'Plus Jakarta Sans',sans-serif}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{background:var(--putih);color:var(--coklat-tua)}

/* tanpa sidebar, tanpa toolbar bawaan */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{display:none!important}
header[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer{display:none!important}
.block-container, [data-testid="stMainBlockContainer"]{max-width:100%!important;padding:1rem 2rem 2rem!important}
h1,h2,h3,h4{color:var(--coklat-tua);letter-spacing:0}

/* ---------- kepala halaman ---------- */
.nav{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.5rem;
  padding:.85rem 1.2rem;margin-bottom:.6rem;background:var(--coklat);border-radius:var(--radius)}
.nav .logo{font-weight:700;font-size:1.25rem;color:#fff}
.nav .ket{font-size:.86rem;color:var(--pasir)}

/* ---------- kepala kartu & seksi ---------- */
.kepala{padding-bottom:.6rem;border-bottom:1px solid var(--pasir)}
.kepala b{display:block;font-size:1rem;font-weight:700;color:var(--coklat-tua)}
.kepala small{display:block;font-size:.82rem;color:var(--redup)}
.judul-seksi{margin:1.6rem 0 .2rem;padding-bottom:.4rem;border-bottom:1px solid var(--pasir)}
.judul-seksi h3{margin:0;padding:0;font-size:1.15rem!important;font-weight:700;color:var(--coklat-tua)!important}
.judul-seksi>span{color:var(--redup);font-size:.85rem}

/* ---------- kartu ---------- */
.card{background:var(--putih);border:1px solid var(--pasir);border-radius:var(--radius);padding:1rem 1.2rem;margin:0 0 .2rem}
.card h4{margin:0 0 .6rem;padding:0;font-size:.95rem;font-weight:700}
.muted{color:var(--redup);font-size:.85rem;margin:.2rem 0 0;line-height:1.6}

/* ---------- keadaan awal ---------- */
.kosong{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:.3rem;text-align:center;
  min-height:26rem;padding:1.5rem;background:var(--krem);border:1px solid var(--pasir);border-radius:var(--radius)}
.kosong b{font-size:1rem}
.kosong span{color:var(--redup);font-size:.86rem}
.card ol{margin:0;padding-left:1.1rem}
.card li{font-size:.86rem;line-height:1.6;margin-bottom:.4rem}

/* ---------- hasil evaluasi ---------- */
.hasil{display:flex;gap:1.2rem;align-items:center}
.hasil h3{margin:.4rem 0 0;padding:0;font-size:1.05rem}
.skor{flex:none;min-width:5.5rem;text-align:center;border-right:1px solid var(--pasir);padding-right:1.2rem}
.skor b{display:block;font-size:2.4rem;line-height:1;color:var(--coklat-tua)}
.skor small{color:var(--redup);font-size:.78rem}
.badge{display:inline-block;padding:.15rem .6rem;border-radius:4px;font-size:.76rem;font-weight:700;color:#fff;background:var(--c)}
.row{display:flex;justify-content:space-between;gap:1rem;font-size:.85rem}
.row span:last-child{font-weight:700;color:var(--coklat)}
.bar{height:6px;background:var(--pasir);margin:.25rem 0 .7rem}
.bar i{display:block;height:100%;background:var(--coklat)}
.alasan{display:flex;gap:.7rem;font-size:.86rem;margin:.55rem 0;line-height:1.5}
.alasan b{flex:none;width:1.25rem;height:1.25rem;border-radius:50%;display:grid;place-items:center;font-size:.7rem;color:#fff}

/* ---------- kotak berbingkai ---------- */
[class*="st-key-kartu_"]{border-radius:var(--radius);border-color:var(--pasir)!important;background:var(--putih)}
[data-testid="stExpander"] details{background:var(--putih);border:1px solid var(--pasir)!important;border-radius:var(--radius)}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{color:var(--coklat-tua)!important;font-weight:600}
div[data-testid="stImage"] img{border-radius:var(--radius)}

/* ---------- tombol ---------- */
.stButton>button, .stDownloadButton>button{border-radius:var(--radius);font-weight:600;border:1px solid var(--karamel);background:var(--putih);color:var(--coklat-tua)}
.stButton>button:hover{border-color:var(--coklat);color:var(--coklat);background:var(--krem)}
.stButton>button[kind="primary"], .stButton>button[data-testid="stBaseButton-primary"], .stDownloadButton>button{background:var(--coklat);border-color:var(--coklat);color:#fff}
.stButton>button[kind="primary"]:hover, .stButton>button[data-testid="stBaseButton-primary"]:hover, .stDownloadButton>button:hover{background:var(--coklat-tua);border-color:var(--coklat-tua);color:#fff}
.stButton>button p, .stDownloadButton>button p{color:inherit!important}
.stButton>button[kind="primary"] p, .stButton>button[data-testid="stBaseButton-primary"] p, .stDownloadButton>button p{color:#fff!important}
.stButton>button:disabled{background:var(--pasir)!important;border-color:var(--pasir)!important;color:var(--redup)!important;opacity:1}
.stButton>button:disabled p{color:var(--redup)!important}

/* ---------- tab, metrik, notifikasi, slider ---------- */
button[data-baseweb="tab"]{font-weight:600;color:var(--redup)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--coklat)}
div[data-baseweb="tab-highlight"]{background-color:var(--coklat)}
div[data-baseweb="tab-border"]{background-color:var(--pasir)}
div[data-testid="stMetric"]{background:var(--krem);border-radius:var(--radius);padding:.6rem .8rem}
div[data-testid="stMetricLabel"] p{color:var(--redup);font-size:.8rem}
div[data-testid="stMetricValue"]{color:var(--coklat-tua);font-size:1.4rem;font-weight:700}
div[data-testid="stAlert"], div[data-testid="stAlertContainer"]{border-radius:var(--radius)}
[data-testid="stAlert"] *{color:var(--coklat-tua)!important}
div[data-testid="stSlider"] [role="slider"]{background:var(--coklat)}
.jejak{color:var(--redup);font-size:.78rem;border-top:1px solid var(--pasir);padding-top:.8rem;margin-top:2rem}

/* ---------- paksa mode terang ---------- */
:where([data-testid="stMarkdownContainer"]) p, :where([data-testid="stMarkdownContainer"]) li{color:var(--coklat-tua)}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *{color:var(--coklat-tua)!important}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{color:var(--redup)!important}
[data-testid="stRadio"] label, [data-testid="stRadio"] label *{color:var(--coklat-tua)}
[data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label *{color:var(--coklat-tua)!important}
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"], [data-testid="stSlider"] [data-testid="stSliderThumbValue"]{color:var(--coklat)!important}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="base-input"]{background-color:#fff!important;border-color:var(--pasir)!important;color:var(--coklat-tua)!important}
[data-baseweb="select"] *, [data-baseweb="input"] input, textarea{color:var(--coklat-tua)!important;-webkit-text-fill-color:var(--coklat-tua)!important}
[data-baseweb="popover"] ul, [data-baseweb="menu"]{background:#fff!important}
[data-baseweb="popover"] li, [data-baseweb="popover"] li *{color:var(--coklat-tua)!important}
[data-baseweb="popover"] li:hover{background:var(--krem)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--krem)!important;border:1px dashed var(--karamel)!important;border-radius:var(--radius)}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] div{color:var(--coklat-tua)!important}
[data-testid="stFileUploaderDropzone"] button{background:#fff!important;color:var(--coklat)!important;border:1px solid var(--karamel)!important;border-radius:var(--radius)}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] *, [data-testid="stFileChip"], [data-testid="stFileChip"] *{background-color:#fff!important;color:var(--coklat-tua)!important}
label[data-baseweb="checkbox"] > span:first-of-type{background-color:#fff!important;border:2px solid var(--karamel)!important;border-radius:4px}
label[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type{background-color:var(--coklat)!important;border-color:var(--coklat)!important}
/* ---------- foto ---------- */
[class*="st-key-kosong"] .kosong{min-height:max(24rem,calc(100vh - 9rem))}
[data-testid="stColumn"] [data-testid="stImage"] img{max-height:68vh;object-fit:contain}

/* ---------- katalog bingkai ---------- */
.st-key-grid_bingkai{display:grid!important;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:.8rem;align-items:start}
.st-key-grid_bingkai>div{width:100%!important;min-width:0}
[class*="st-key-item_"]{gap:.4rem}
[class*="st-key-item_"] [data-testid="stCaptionContainer"]{text-align:center}
[class*="st-key-item_"] [data-testid="stImage"] img{width:100%}

/* ---------- layar HP ---------- */
@media (max-width:640px){
  .block-container, [data-testid="stMainBlockContainer"]{padding:.8rem .8rem 2rem!important}
  .nav{padding:.75rem 1rem}
  .nav .ket{font-size:.78rem}
  [data-testid="stColumn"]:has(.st-key-kosong){display:none}
  .stElementContainer:has(.stDownloadButton), .stDownloadButton, .stDownloadButton>button{width:100%!important}
  .hasil{gap:.9rem;padding:.9rem}
  .skor{min-width:4.5rem;padding-right:.9rem}
  .st-key-grid_bingkai{grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================
# Komponen HTML kecil
# =====================================================================
def html(isi):
    st.markdown(isi, unsafe_allow_html=True)


def kartu(isi, kelas=""):
    html(f'<div class="card {kelas}">{isi}</div>')


def kepala_kartu(judul, ket=""):
    html(f'<div class="kepala"><b>{judul}</b><small>{ket}</small></div>')


def judul_seksi(judul, keterangan=""):
    html(f'<div class="judul-seksi"><h3>{judul}</h3><span>{keterangan}</span></div>')


def bar(label, nilai, teks=None):
    return (
        f'<div class="row"><span>{label}</span><span>{teks or format(nilai, ".0%")}</span></div>'
        f'<div class="bar"><i style="width:{max(0, min(1, nilai)) * 100:.0f}%"></i></div>'
    )


html(
    '<div class="nav"><div class="logo">FrameFit</div>'
    '<div class="ket">Virtual try-on dan evaluasi kecocokan bingkai kacamata</div></div>'
)


# =====================================================================
# Sumber daya (model, detektor, katalog)
# =====================================================================
@st.cache_resource(show_spinner="Memuat model dan katalog…")
def muat():
    return vt.load_catalog(KATALOG), vt.FaceDetector(), load_model(MODEL)


try:
    katalog_dasar, detector, bundle = muat()
except Exception as e:
    st.error(f"Gagal memuat sumber daya: {e}")
    st.info(
        "Pastikan folder `katalog/`, `model_bentuk_wajah.joblib`, `fitur_wajah.py`, `klasifikasi_wajah.py` "
        "dan `virtual_tryon.py` ada di folder yang sama dengan app.py."
    )
    st.stop()
katalog = katalog_dasar  # diganti di bawah bila ada bingkai unggahan
bingkai = katalog["bingkai"]
DIR_UNGGAH = Path(katalog_dasar["folder"]) / "unggahan"


@st.cache_resource(show_spinner=False)
def rgba_bingkai(fid):
    return vt.load_frame(katalog, fid)


@st.cache_data(show_spinner=False)
def thumb(fid, lebar=260):
    """Thumbnail bingkai di atas latar krem hangat."""
    rgba = rgba_bingkai(fid)
    s = lebar / rgba.shape[1]
    r = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    a = r[:, :, 3:4] / 255
    return np.clip(
        r[:, :, 2::-1] * a + np.array([247, 241, 234]) * (1 - a), 0, 255
    ).astype(np.uint8)


def pilih(fid):
    st.session_state.fid = fid


# =====================================================================
# Bingkai dari e-commerce (unggahan)
# =====================================================================
FLAG_TEKS = {
    "latar_ramai": "Latar foto ramai (foto model/lifestyle) sehingga bingkai sulit dipisahkan. "
    "Pakai foto produk berlatar polos, atau centang opsi latar ramai.",
    "bingkai_tidak_terdeteksi": "Bingkai tidak terdeteksi. Biasanya bingkai atau lensanya terlalu pucat terhadap latar.",
    "file_rusak": "File gambar tidak bisa dibaca.",
    "kurang_simetris": "Foto tampaknya tidak tampak depan (miring); hasil pemasangan bisa ikut miring.",
    "rasio_aspek_tidak_lazim": "Rasio lebar/tinggi tidak lazim: mungkin bukan tampak depan atau bingkai terpotong.",
    "menyentuh_tepi_gambar": "Bingkai menyentuh tepi gambar (terpotong). Pakai foto yang menampilkan bingkai utuh.",
    "resolusi_rendah": "Resolusi bingkai rendah; hasil bisa buram.",
    "terlalu_tipis_atau_pucat": "Bingkai sangat tipis/pucat; hasil pemotongan mungkin kurang utuh.",
}


@st.cache_data(show_spinner="Memotong bingkai dari fotonya…", max_entries=20)
def potong_bingkai(data, coba_latar_ramai):
    """Foto produk -> PNG transparan, memakai pipeline Tahap 4 (segment_frame)."""
    kb.GRABCUT_FALLBACK = bool(coba_latar_ramai)
    fd, tmp = tempfile.mkstemp(suffix=".img")
    os.close(fd)
    try:
        Path(tmp).write_bytes(data)
        gambar, alpha = kb.load_image(tmp)
    finally:
        os.unlink(tmp)
    if gambar is None:
        return None, {"flags": ["file_rusak"]}
    return kb.segment_frame(gambar, alpha)


def on_checker(rgba, size=14):
    """Pratinjau PNG transparan di atas kotak-kotak netral."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    bg = (
        np.where(((yy // size + xx // size) % 2)[:, :, None] == 0, 242, 226)
        .astype(np.float32)
        .repeat(3, axis=2)
    )
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    return np.clip(rgba[:, :, :3][:, :, ::-1] * a + bg * (1 - a), 0, 255).astype(
        np.uint8
    )


def tampilkan_peringatan(flags):
    for f in flags:
        if f in FLAG_TEKS:
            st.warning(FLAG_TEKS[f])


def buat_bingkai_unggahan(
    data_kaca, nama_berkas, rgba_kaca, info_kaca, gaya_kaca, nama_kaca
):
    """Simpan PNG hasil potong dan susun entri katalog untuk sesi ini."""
    fid_up = "unggahan-" + hashlib.md5(data_kaca).hexdigest()[:8]
    DIR_UNGGAH.mkdir(parents=True, exist_ok=True)
    if not (DIR_UNGGAH / f"{fid_up}.png").exists():
        cv2.imencode(".png", rgba_kaca)[1].tofile(str(DIR_UNGGAH / f"{fid_up}.png"))
    flags_up = [f for f in info_kaca["flags"] if f != "sudah_transparan"]
    return {
        "id": fid_up,
        "nama": nama_kaca.strip() or "Bingkai unggahan",
        "gaya": gaya_kaca,
        "file": f"unggahan/{fid_up}.png",
        "produk_folder": fid_up,
        "sumber_file": nama_berkas,
        "url_sumber": None,
        "lebar_px": int(info_kaca["lebar_px"]),
        "tinggi_px": int(info_kaca["tinggi_px"]),
        "rasio_aspek": float(info_kaca["rasio_aspek"]),
        "simetri": float(info_kaca["simetri"]),
        "jembatan_y_rasio": float(info_kaca["jembatan_y_rasio"]),
        "status_qc": "PERIKSA" if flags_up else "OK",
        "catatan_qc": flags_up,
        "bentuk_wajah_sangat_cocok": kb.faces_for_style(gaya_kaca, "sangat_cocok"),
        "bentuk_wajah_cukup_cocok": kb.faces_for_style(gaya_kaca, "cukup_cocok"),
    }


# =====================================================================
# Input: foto wajah (kiri) dan bingkai e-commerce (kanan)
# =====================================================================
# Ukuran/posisi bingkai: slider-nya digambar di dekat foto (lihat kontrol_bingkai),
# nilainya dibaca dari session_state agar sudah tersedia sebelum slider tergambar.
skala = st.session_state.get("skala", 1.0)
geser = st.session_state.get("geser", 0.0)

# Dua kolom: foto di kiri, isian dan hasil di kanan. Di layar HP kolom otomatis bertumpuk.
_foto_lama = {"Unggah": "foto_unggah", "Kamera (jepret)": "foto_jepret"}.get(
    st.session_state.get("sumber", "Unggah")
)
ada_foto = st.session_state.get("snap" if _foto_lama is None else _foto_lama) is not None

kiri, kanan = st.columns([1.1, 1], gap="large")
with kanan:
    panel = st.expander("Foto dan bingkai kacamata", expanded=not ada_foto)
    kol_foto, kol_kaca = panel.container(), panel.container()

with kol_foto:
    with st.container(border=True, key="kartu_foto"):
        kepala_kartu("Foto wajah", "Tampak depan, cahaya merata, tanpa kacamata")
        sumber = st.radio(
            "Sumber foto",
            ["Unggah", "Kamera (jepret)", "Kamera langsung"],
            key="sumber",
            horizontal=True,
            label_visibility="collapsed",
        )
        LIVE = sumber == "Kamera langsung"
        berkas = None
        if sumber == "Unggah":
            berkas = st.file_uploader(
                "Foto wajah tampak depan",
                type=["jpg", "jpeg", "png", "webp"],
                key="foto_unggah",
                label_visibility="collapsed",
            )
        elif sumber == "Kamera (jepret)":
            berkas = st.camera_input(
                "Ambil foto", key="foto_jepret", label_visibility="collapsed"
            )
        else:
            st.caption(
                "Tekan START di panel kamera, lalu klik “Analisis wajah” untuk menghitung kecocokan."
            )

extra = None
with kol_kaca:
    with st.container(border=True, key="kartu_kaca"):
        kepala_kartu(
            "Bingkai dari e-commerce", "Opsional, untuk mencoba kacamata dari foto produk"
        )
        berkas_kaca = st.file_uploader(
            "Foto produk kacamata (tampak depan)",
            type=["jpg", "jpeg", "png", "webp"],
            key="kaca",
            label_visibility="collapsed",
        )
        if berkas_kaca is not None:
            data_kaca = berkas_kaca.getvalue()
            rgba_kaca, info_kaca = potong_bingkai(
                data_kaca, st.session_state.get("ramai", False)
            )
            c_img, c_form = st.container(), st.container()
            with c_form:
                ramai = st.checkbox(
                    "Latar fotonya ramai (foto model)",
                    key="ramai",
                    help="Mencoba memisahkan bingkai dari latar ramai. Lebih lambat dan hasilnya kurang andal.",
                )
                gaya_kaca = st.selectbox(
                    "Gaya bingkai",
                    kb.STYLES,
                    index=None,
                    placeholder="Pilih sesuai bentuk lensa",
                    format_func=lambda g: GAYA.get(g, g),
                )
                nama_kaca = st.text_input("Nama produk (opsional)")
            with c_img:
                if rgba_kaca is not None:
                    st.image(
                        on_checker(rgba_kaca),
                        caption="Pastikan tepinya rapi dan lensa bening transparan.",
                        width="stretch",
                    )
            if rgba_kaca is None:
                st.error("Bingkai tidak berhasil dipisahkan dari latar.")
                tampilkan_peringatan(info_kaca["flags"])
            else:
                tampilkan_peringatan(info_kaca["flags"])
                if gaya_kaca is None:
                    st.info(
                        "Pilih gaya bingkai agar kecocokan dengan wajahmu bisa dihitung."
                    )
                else:
                    extra = buat_bingkai_unggahan(
                        data_kaca,
                        berkas_kaca.name,
                        rgba_kaca,
                        info_kaca,
                        gaya_kaca,
                        nama_kaca,
                    )
        else:
            st.caption(
                "Unggah foto produk berlatar polos agar pemotongan bingkai lebih rapi."
            )

# katalog aktif = katalog toko + bingkai unggahan (hanya untuk sesi ini; katalog asli tidak diubah)
if extra:
    katalog = {
        **katalog_dasar,
        "bingkai": [extra] + katalog_dasar["bingkai"],
        "indeks": {**katalog_dasar["indeks"], extra["id"]: extra},
    }
    bingkai = katalog["bingkai"]
    if (
        st.session_state.get("kaca_kunci") != extra["id"]
    ):  # unggahan baru -> langsung dicoba
        st.session_state.kaca_kunci = extra["id"]
        st.session_state.fid = extra["id"]
else:
    st.session_state.kaca_kunci = None


# =====================================================================
# Komponen tampilan yang dipakai berulang
# =====================================================================
def kontrol_bingkai():
    """Slider ukuran dan posisi bingkai (nilainya dibaca lewat session_state)."""
    with st.container(border=True, key="kartu_atur"):
        kepala_kartu("Penyesuaian bingkai", "Geser jika bingkai kurang pas")
        c1, c2 = st.columns(2, gap="medium")
        c1.slider("Ukuran bingkai", 0.80, 1.20, 1.00, 0.01, key="skala")
        c2.slider("Posisi vertikal", -0.15, 0.15, 0.0, 0.01, key="geser")


def pemilih_bingkai(fid_aktif, proba=None):
    judul_seksi("Pilih bingkai", "Klik salah satu untuk langsung mencobanya")
    gaya_ada = sorted({x["gaya"] for x in bingkai})
    filt = st.radio(
        "Gaya",
        ["semua"] + gaya_ada,
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda g: "Semua" if g == "semua" else GAYA.get(g, g),
        key="filter_gaya",
    )
    aturan = katalog["aturan_kecocokan"]
    daftar = [x for x in bingkai if filt in ("semua", x["gaya"])]
    with st.container(height=480, border=True, key="kartu_grid"):
        grid = st.container(key="grid_bingkai")
        for x in daftar:
            with grid.container(key=f'item_{x["id"]}'):
                st.image(thumb(x["id"]), width="stretch")
                teks = GAYA.get(x["gaya"], x["gaya"])
                if proba is not None:
                    teks += f" ({ev.skor_bentuk(aturan, x['gaya'], proba):.0%})"
                st.caption(teks)
                st.button(
                    "Unggahanmu" if x["id"].startswith("unggahan-") else x["id"],
                    key=f'p_{x["id"]}',
                    on_click=pilih,
                    args=(x["id"],),
                    width="stretch",
                    type="primary" if x["id"] == fid_aktif else "secondary",
                )


# =====================================================================
# Ambil gambar: kamera langsung / unggah / jepret
# =====================================================================
if LIVE:
    if not ADA_WEBRTC:
        st.error("Kamera langsung membutuhkan paket `streamlit-webrtc`.")
        st.code("pip install streamlit-webrtc", language="bash")
        st.info(
            "Pastikan juga `kamera_langsung.py` ada di folder yang sama dengan app.py. "
            "Sementara itu, pakai sumber “Unggah” atau “Kamera (jepret)”."
        )
        st.stop()
    fid_live = st.session_state.get("fid")
    if fid_live not in katalog["indeks"]:
        fid_live = bingkai[0]["id"]
    
    with kiri:
        ctx = webrtc_streamer(
            key="tryon-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=TryOnProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": KAMERA_LEBAR},
                    "height": {"ideal": KAMERA_TINGGI},
                    "frameRate": {"ideal": 20, "max": 24},
                },
                "audio": False,
            },
            rtc_configuration={
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]},
                    {"urls": ["stun:stun1.l.google.com:19302"]},
                    {"urls": ["stun:stun.cloudflare.com:3478"]},
                ]
            },
            async_processing=True,
        )

        proc = ctx.video_processor

        if proc is not None:
            proc.atur(rgba_bingkai(fid_live), skala, geser)

            status_kamera = proc.status()

            st.caption(
                f"Frame diterima: {status_kamera['jumlah_frame']}"
            )

            if status_kamera["error"]:
                st.error(status_kamera["error"])
            elif status_kamera["jumlah_frame"] > 0:
                if status_kamera["ada_wajah"]:
                    st.success("Wajah berhasil terdeteksi.")
                else:
                    st.info("Kamera aktif, tetapi wajah belum terdeteksi.")
        else:
            st.info("Processor belum aktif. Tekan START pada kamera.")

        st.caption(
            f"Bingkai di kamera: **{katalog['indeks'][fid_live]['nama']}**"
        )

        if st.button(
            "Analisis wajah",
            type="primary",
            width="stretch",
            disabled=proc is None,
            help="Mengambil frame saat ini untuk klasifikasi bentuk wajah dan skor kecocokan.",
        ):
            frame = proc.frame_terakhir() if proc is not None else None

            if frame is None:
                st.warning(
                    "Belum ada gambar dari kamera. Tunggu sebentar lalu coba lagi."
                )
            else:
                st.session_state.snap = frame
                st.session_state.snap_n = st.session_state.get("snap_n", 0) + 1

        kontrol_bingkai()

    img = st.session_state.get("snap")
    if img is None:
        with kanan:
            kartu(
                '<h4>Kamera langsung</h4>'
                '<p class="muted">1. Tekan START dan izinkan akses kamera.<br>'
                "2. Hadapkan wajah lurus ke kamera; bingkai langsung terpasang.<br>"
                "3. Geser ukuran/posisi, lalu klik “Analisis wajah”.</p>"
            )
            st.caption(
                "Kamera browser hanya jalan lewat localhost atau HTTPS. "
                "Bingkai bisa diganti dari daftar di bagian bawah."
            )
        pemilih_bingkai(fid_live)  # pemilih tetap tersedia sebelum analisis
        st.stop()
    data = f"live-{st.session_state.snap_n}".encode()
else:
    if berkas is None:
        with kiri:
            with st.container(key="kosong"):
                html(
                    '<div class="kosong"><b>Belum ada foto</b>'
                    "<span>Unggah foto wajah tampak depan untuk mencoba bingkai "
                    "dan melihat skor kecocokannya.</span></div>"
                )
        st.stop()

    data = berkas.getvalue()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Foto tidak bisa dibaca. Coba berkas JPG atau PNG lain.")
        st.stop()

s = MAKS_SISI / max(img.shape[:2])
if s < 1:
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
H, W = img.shape[:2]


# =====================================================================
# Analisis wajah (sekali per foto)
# =====================================================================
def analisis(bgr):
    t0 = time.perf_counter()
    lm, yaw, n = detector.detect(bgr)
    t1 = time.perf_counter()
    if lm is None:
        return None
    pred = predict_shape(bundle, extract_features(lm, bgr.shape[1], bgr.shape[0]))
    return {
        "lm": lm,
        "yaw": yaw,
        "n": n,
        "pred": pred,
        "t_deteksi": t1 - t0,
        "t_klasifikasi": time.perf_counter() - t1,
    }


kunci = hashlib.md5(data).hexdigest()
if st.session_state.get("kunci") != kunci:
    st.session_state.kunci = kunci
    st.session_state.A = analisis(img)
    if st.session_state.A:
        st.session_state.fid = (
            extra["id"]
            if extra
            else ev.rekomendasi(katalog_dasar, st.session_state.A["pred"], n=1)[0]
        )
        if LIVE:  # sinkronkan bingkai rekomendasi ke video langsung
            st.rerun()
A = st.session_state.A
if A is None:
    st.error("Wajah tidak terdeteksi. Gunakan foto tampak depan dengan cahaya cukup.")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width="stretch")
    st.stop()
fid = st.session_state.get("fid")
if fid not in katalog["indeks"]:  # mis. unggahan sudah dihapus
    fid = ev.rekomendasi(katalog_dasar, A["pred"], n=1)[0]


def pasang(frame_id):
    t0 = time.perf_counter()
    out, geo = vt.try_on(img, rgba_bingkai(frame_id), A["lm"], skala, geser)
    t = time.perf_counter() - t0
    pipi = ev.lebar_pipi_px(A["lm"], W, H, geo["sudut_derajat"])
    return out, geo, ev.evaluasi(katalog, frame_id, A["pred"], geo, pipi), t


try:
    out, geo, hasil, t_overlay = pasang(fid)
except ValueError as e:
    st.error(str(e))
    st.stop()

peringatan = []
if A["n"] > 1:
    peringatan.append("Terdeteksi lebih dari satu wajah; dipakai yang terbesar.")
if A["yaw"] is not None and abs(A["yaw"]) > 15:
    peringatan.append(
        f"Kepala menoleh {abs(A['yaw']):.0f}°; pemasangan dan prediksi kurang akurat."
    )
if geo["lebar_pelipis_px"] < 150:
    peringatan.append("Wajah kecil di foto; hasil bingkai bisa kurang tajam.")


# =====================================================================
# Tampilan hasil
# =====================================================================
def tab_evaluasi(b, pred, warna):
    asal = "unggahan e-commerce" if fid.startswith("unggahan-") else fid
    kartu(
        f'<div class="skor"><b>{hasil["skor"]}</b><small>dari 100</small></div>'
        f'<div><span class="badge" style="--c:{warna}">{hasil["kategori"]}</span>'
        f'<h3>{b["nama"]}</h3><p class="muted">Gaya {GAYA.get(b["gaya"], b["gaya"])}, {asal}</p></div>',
        "hasil",
    )
    urut = sorted(pred["proba"].items(), key=lambda kv: -kv[1])[:3]
    bars = "".join(bar(ev.NAMA_WAJAH.get(c, c), p) for c, p in urut)
    kartu(
        f'<h4>Bentuk wajah: {ev.NAMA_WAJAH.get(pred["label"], pred["label"])}</h4>{bars}'
    )
    kartu(
        "<h4>Rincian skor</h4>"
        + bar("Kecocokan bentuk (60%)", hasil["skor_bentuk"])
        + bar("Proporsi geometri (40%)", hasil["skor_proporsi"])
    )
    rows = "".join(
        f'<div class="alasan"><b style="background:{WARNA_STATUS[st_]}">{IKON[st_]}</b><span>{txt}</span></div>'
        for st_, txt in hasil["alasan"]
    )
    kartu(f"<h4>Alasan</h4>{rows}")


def tab_alternatif(pred):
    st.caption(
        "Bingkai dengan kecocokan bentuk tertinggi untuk wajahmu, satu per gaya."
    )
    for alt in ev.rekomendasi(katalog_dasar, pred, kecuali=fid, n=3):
        _, _, h2, _ = pasang(alt)
        info = katalog["indeks"][alt]
        with st.container(border=True, key=f"kartu_alt_{alt}"):
            c1, c2 = st.columns([1, 1.4], vertical_alignment="center")
            c1.image(thumb(alt), width="stretch")
            c2.markdown(
                f'**{info["nama"]}**  \n'
                f'<span class="muted">{GAYA.get(info["gaya"], "")} | skor {h2["skor"]} | {h2["kategori"]}</span>',
                unsafe_allow_html=True,
            )
            c2.button("Coba bingkai ini", key=f"alt_{alt}", on_click=pilih, args=(alt,))


def tab_teknis():
    total = A["t_deteksi"] + A["t_klasifikasi"] + t_overlay
    m1, m2 = st.columns(2)
    m1.metric("Deteksi wajah", f"{A['t_deteksi'] * 1000:.0f} ms")
    m2.metric("Fitur + klasifikasi", f"{A['t_klasifikasi'] * 1000:.0f} ms")
    m1.metric("Overlay bingkai", f"{t_overlay * 1000:.0f} ms")
    m2.metric("Total / gambar", f"{total * 1000:.0f} ms")
    tm = bundle.get("test_metrics", {})
    kartu(
        f'<h4>Informasi model</h4><p class="muted">{bundle.get("model_name", "-")} · '
        f'macro-F1 uji {tm.get("f1_macro", float("nan")):.2f} · akurasi uji {tm.get("akurasi", float("nan")):.2f}</p>'
        f'<p class="muted">Foto {W}×{H} px · lebar pelipis {geo["lebar_pelipis_px"]:.0f} px · '
        f'jarak pupil {geo["jarak_pupil_px"]:.0f} px · sudut {geo["sudut_derajat"]:.1f}°</p>'
    )


b, pred, warna = katalog["indeks"][fid], A["pred"], WARNA[hasil["kategori"]]

with kiri:
    if LIVE:
        st.caption("Foto yang dianalisis (dari kamera, dengan bingkai terpilih):")
    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), width="stretch")
    st.download_button(
        "Unduh hasil",
        cv2.imencode(".png", out)[1].tobytes(),
        f"tryon_{fid}.png",
        "image/png",
    )
    for w in peringatan:
        st.warning(w)
    if not LIVE:
        kontrol_bingkai()

with kanan:
    tab1, tab2, tab3 = st.tabs(["Evaluasi", "Alternatif", "Teknis"])
    with tab1:
        tab_evaluasi(b, pred, warna)
    with tab2:
        tab_alternatif(pred)
    with tab3:
        tab_teknis()

pemilih_bingkai(fid, pred["proba"])
html(
    '<div class="jejak">Rekomendasi berdasarkan geometri wajah, bukan pengganti saran optisi.</div>'
)
