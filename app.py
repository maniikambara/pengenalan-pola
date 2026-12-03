"""Aplikasi web Sistem Klasifikasi Instrumen Musik (subbab 3.3.6).

Antarmuka memakai Streamlit dengan tata letak dan gaya visual sesuai prototipe Make.
Seluruh proses inti dipanggil dari modul cbr_core.
"""
import hashlib
import hmac
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
import streamlit as st
import cbr_core as C
from cbr_core import BARIS, KELAS, TIDAK_DIKETAHUI, BerkasTidakValid, Sistem, boleh_evaluasi

st.set_page_config(
    page_title="Sistem Klasifikasi Instrumen Musik (CBR + Template Matching)",
    layout="wide",
    initial_sidebar_state="collapsed",
)



def _kode_peneliti():
    """Kode akses Peneliti dari variabel lingkungan atau st.secrets (Streamlit Community Cloud)."""
    if os.environ.get("CBR_KODE_PENELITI"):
        return os.environ["CBR_KODE_PENELITI"], False
    try:
        kode = st.secrets.get("CBR_KODE_PENELITI")
    except Exception:          # tidak ada secrets.toml
        kode = None
    return (str(kode), False) if kode else ("peneliti", True)


KODE_PENELITI, KODE_BAWAAN = _kode_peneliti()
NAMA_KONF = C.NAMA_KONFIGURASI
NAMA_TEKNIK = C.TEKNIK
NAMA_METODE = C.METODE
PILIHAN_N = [12, 24, 48, 96]

WARNA_KELAS = {
    "keyboard": "#6366F1",
    "mallet": "#F59E0B",
    "guitar": "#EC4899",
    "flute": "#14B8A6",
    "bass": "#3B82F6",
    "reed": "#8B5CF6",
    TIDAK_DIKETAHUI: "#94A3B8",
}

BERKAS_CONTOH_KANDIDAT = [
    "guitar_acoustic_001-032-050.wav",
    "mallet_acoustic_001-030-025.wav",
    "flute_acoustic_000-062-050.wav",
    "keyboard_acoustic_000-044-075.wav",
    "bass_acoustic_000-024-050.wav",
    "reed_acoustic_000-055-100.wav",
    "brass_acoustic_000-050-127.wav",
]

SKENARIO_OPSI = [
    "Skenario 1 Teknik Retrieval (DTW, Konvolusi, Gabungan)",
    "Skenario 2 Metode Revise (Highest Pick, Overall Pick)",
    "Skenario 3 Nilai N (12, 24, 48, 96)",
    "Skenario 4 Konfigurasi Fitur (MFCC, Spectral Contrast, Gabungan)",
    "Pengaturan Kustom",
]


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def angka(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def konf_pendek(k):
    return {
        "mfcc": "MFCC",
        "sc": "Spectral Contrast",
        "gabungan": "Gabungan",
    }.get(k, k)


def label_kelas(k):
    return TIDAK_DIKETAHUI if k == TIDAK_DIKETAHUI else k.replace("_", " ").title()


@st.cache_resource
def muat_sistem():
    return Sistem(C.ROOT)


@st.cache_data(show_spinner=False)
def _baca_json(path, waktu_ubah):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hasil_skenario():
    """Isi hasil_skenario.json (dibaca ulang hanya bila berkasnya berubah), atau None."""
    p = C.MODEL / "hasil_skenario.json"
    return _baca_json(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner=False, max_entries=16)
def muat_retrieve(path, waktu_ubah):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def bawaan():
    """Teknik, metode revise, threshold, dan N terpilih pada data validasi (hasil_skenario.json)."""
    h = hasil_skenario()
    if h:
        t = h["terpilih"]
        return t["teknik"], t["metode"], t["theta"], t["N"]
    return "gabungan", "overall", C.THETA_BAWAAN, C.N_BAWAAN


def konf_bawaan(daftar):
    """Konfigurasi fitur terpilih pada data validasi bila tersedia, selain itu gabungan."""
    h = hasil_skenario()
    pilihan = h["terpilih"].get("konfigurasi") if h else None
    if pilihan in daftar:
        return pilihan
    return "gabungan" if "gabungan" in daftar else daftar[0]


# Berkas contoh dicari di data/contoh (ikut di repositori dan deploy) lalu di data/audio.
FOLDER_CONTOH = [C.DATA / "contoh", C.DATA / "audio"]


def path_contoh(nama):
    return next((f / nama for f in FOLDER_CONTOH if (f / nama).exists()), None)


def daftar_contoh():
    return [nama for nama in BERKAS_CONTOH_KANDIDAT if path_contoh(nama)]


def validasi_berkas(kunci, isi, nama):
    """Praproses sekali per berkas; hasilnya disimpan di sesi agar tidak diulang setiap interaksi."""
    simpan = st.session_state.get("validasi_berkas")
    if simpan and simpan[0] == kunci:
        return simpan[1], simpan[2]
    try:
        durasi, galat = len(C.praproses(isi, nama)) / C.SR, None
    except BerkasTidakValid as e:
        durasi, galat = None, str(e)
    st.session_state["validasi_berkas"] = (kunci, durasi, galat)
    return durasi, galat


def svg_icon(name="wave", size=24, stroke=1.7):
    paths = {
        "wave": '<path d="M3 10v4m4-7v10m5-14v20m5-16v12m4-9v6"/>',
        "upload": '<path d="M12 16V3m-5 5 5-5 5 5M4 16v4h16v-4"/>',
        "check": '<path d="m5 12 4 4L19 6"/>',
        "guitar": '<path d="m13 10 7-7 2 2-7 7M13 10c-4-3-5 1-6 2-5-1-7 5-3 8s9 0 8-4c2-1 4-3 1-6Z"/><circle cx="8" cy="16" r="1.5"/>',
        "keyboard": '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M7 6v12m5-12v12m5-12v12M5 6v6m5-6v6m5-6v6"/>',
        "mallet": '<path d="m5 20 9-12m5 12L10 8"/><rect x="13" y="3" width="7" height="5" rx="2" transform="rotate(35 16 5)"/><rect x="3" y="3" width="7" height="5" rx="2" transform="rotate(-35 6 5)"/>',
        "flute": '<path d="m3 19 16-16 3 3L6 22Zm3-3 3 3m1-7 3 3m1-7 3 3"/>',
        "bass": '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
        "reed": '<path d="M12 2v16m-4-11h8m-7 5h6m-4 6h2"/><circle cx="12" cy="20" r="2"/>',
        TIDAK_DIKETAHUI: '<circle cx="12" cy="12" r="9"/><path d="M9 8a3 3 0 0 1 6 1c0 2-3 2-3 5m0 3h.01"/>',
    }
    body = paths.get(name, paths["wave"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def dropzone_bg_uri():
    import math

    bars = []
    n_bars = 49
    width = 340
    step = 6.8
    start_x = (width - (n_bars - 1) * step) / 2
    for i in range(n_bars):
        h = 10 + abs(math.sin(i * 1.8) * math.cos(i * 0.27)) * 66
        op = 0.3 + (math.sin(i * 0.2) ** 2) * 0.7
        x = start_x + i * step
        y = (90 - h) / 2
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="3" height="{h:.1f}" '
            f'rx="1.5" fill="#948BEB" fill-opacity="{op:.2f}"/>'
        )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="340" height="90" viewBox="0 0 340 90">'
        + "".join(bars)
        + "</svg>"
    )
    return "data:image/svg+xml;utf8," + quote(svg)


def icon_uri(svg_inner, color="#6B6F85", size=17):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{svg_inner}</svg>'
    )
    return "data:image/svg+xml;utf8," + quote(svg)


def upload_icon_uri():
    return icon_uri('<path d="M12 16V3m-5 5 5-5 5 5M4 16v4h16v-4"/>', color="#4F46E5", size=22)


def inject_styles():
    wf_uri = dropzone_bg_uri()
    up_uri = upload_icon_uri()
    wave_white = icon_uri('<path d="M3 10v4m4-7v10m5-14v20m5-16v12m4-9v6"/>', color="#FFFFFF", size=16)
    wave_muted = icon_uri('<path d="M3 10v4m4-7v10m5-14v20m5-16v12m4-9v6"/>', color="#6B6F85", size=16)
    eval_white = icon_uri('<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M7 6v12m5-12v12m5-12v12"/>', color="#FFFFFF", size=16)
    eval_muted = icon_uri('<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M7 6v12m5-12v12m5-12v12"/>', color="#6B6F85", size=16)
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        :root {{
            --primary: #4F46E5;
            --primary-hover: #4338CA;
            --coral: #FF6B5B;
            --text: #14132B;
            --muted: #6B6F85;
            --border: #E6E8F0;
            --bg: #F6F7FB;
        }}

        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--bg) !important;
            color: var(--text);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            overflow-x: clip;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            pointer-events: none !important;
        }}
        [data-testid="stHeader"] button {{
            pointer-events: auto !important;
        }}
        [data-testid="stDecoration"], [data-testid="stToolbar"], #MainMenu, footer {{
            display: none !important;
        }}
        [data-testid="stSidebarCollapsedControl"],
        button[data-testid="stExpandSidebarButton"] {{
            top: 24px !important;
            left: 10px !important;
            z-index: 999 !important;
        }}

        .stMainBlockContainer, [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewBlockContainer"] {{
            max-width: 1376px !important;
            padding: 0 40px 48px !important;
            margin: 0 auto !important;
        }}
        .stMain > div:first-child {{
            padding-top: 0 !important;
        }}

        .st-key-top_header {{
            position: relative !important;
            background: #FFFFFF !important;
            padding: 18px 0 !important;
            margin: 0 0 28px 0 !important;
            width: 100% !important;
        }}
        .st-key-top_header::before {{
            content: "";
            position: absolute;
            top: 0;
            bottom: 0;
            left: -100vw;
            right: -100vw;
            background: #FFFFFF;
            border-bottom: 1px solid var(--border);
            z-index: 0;
        }}
        .st-key-top_header > * {{
            position: relative;
            z-index: 1;
        }}
        .st-key-top_header [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
        }}

        .brand-wrap {{
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 2px 0;
        }}
        .brand-icon {{
            width: 48px;
            height: 48px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: var(--primary);
            color: #FFFFFF;
            box-shadow: 0 5px 14px rgba(79, 70, 229, 0.16);
            flex-shrink: 0;
        }}
        .brand-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 18px;
            font-weight: 700;
            letter-spacing: -0.6px;
            color: var(--text);
            line-height: 1.25;
            margin: 0;
            white-space: nowrap;
        }}
        .brand-sub {{
            font-size: 12px;
            color: var(--muted);
            margin: 4px 0 0;
            line-height: 1.3;
        }}

        .st-key-nav_pill {{
            background: #F3F4F9;
            border: 1px solid #ECEEF5;
            border-radius: 40px;
            padding: 5px !important;
            gap: 4px !important;
            width: fit-content !important;
            margin-left: auto !important;
        }}
        .st-key-nav_pill button {{
            border-radius: 30px !important;
            padding: 9px 20px !important;
            min-height: 40px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            border: 0 !important;
            box-shadow: none !important;
            white-space: nowrap !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 8px !important;
            transition: all .2s ease !important;
        }}
        .st-key-nav_klasifikasi button::before,
        .st-key-nav_evaluasi button::before {{
            content: "";
            width: 16px;
            height: 16px;
            display: inline-block;
            background-repeat: no-repeat;
            background-position: center;
            background-size: 16px 16px;
            flex-shrink: 0;
        }}
        .st-key-nav_klasifikasi button[data-testid="stBaseButton-primary"]::before {{
            background-image: url("{wave_white}");
        }}
        .st-key-nav_klasifikasi button[data-testid="stBaseButton-secondary"]::before {{
            background-image: url("{wave_muted}");
        }}
        .st-key-nav_evaluasi button[data-testid="stBaseButton-primary"]::before {{
            background-image: url("{eval_white}");
        }}
        .st-key-nav_evaluasi button[data-testid="stBaseButton-secondary"]::before {{
            background-image: url("{eval_muted}");
        }}
        .st-key-nav_pill button[kind="primary"],
        .st-key-nav_pill button[data-testid="stBaseButton-primary"] {{
            background: var(--primary) !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 8px rgba(79, 70, 229, 0.20) !important;
        }}
        .st-key-nav_pill button[kind="secondary"],
        .st-key-nav_pill button[data-testid="stBaseButton-secondary"] {{
            background: transparent !important;
            color: var(--muted) !important;
        }}
        .st-key-nav_pill button[kind="secondary"]:hover,
        .st-key-nav_pill button[data-testid="stBaseButton-secondary"]:hover {{
            background: rgba(255,255,255,0.75) !important;
            color: var(--text) !important;
        }}

        .page-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 27px;
            font-weight: 700;
            letter-spacing: -1px;
            color: var(--text);
            margin: 0 0 22px 0;
            line-height: 1.2;
        }}

        [class*="st-key-card_"] {{
            background: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            padding: 24px 26px !important;
            box-shadow: 0 4px 6px -4px rgba(20, 19, 43, 0.02), 0 12px 28px -14px rgba(20, 19, 43, 0.07) !important;
        }}
        .st-key-card_result {{
            background: linear-gradient(135deg, #FFFFFF 35%, #FBFAFF 70%, #F3F1FF 100%) !important;
            border-color: #DEDDF0 !important;
            min-height: 525px;
        }}

        .card-heading {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 14px;
        }}
        .card-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 16px;
            font-weight: 700;
            letter-spacing: -0.35px;
            color: var(--text);
            margin: 0;
            line-height: 1.3;
        }}
        .section-number {{
            font-variant-numeric: tabular-nums;
            color: #9597AE;
            font-size: 12px;
            font-weight: 500;
            background: #F7F8FB;
            border-radius: 8px;
            padding: 5px 8px;
            line-height: 1;
        }}

        .st-key-dropzone_box [data-testid="stFileUploader"] > label {{
            display: none !important;
        }}
        .st-key-dropzone_box [data-testid="stFileUploaderDropzone"] {{
            min-height: 220px !important;
            border: 1.5px dashed #CECAEB !important;
            background-color: #FAFAFE !important;
            background-image: url("{up_uri}"), url("{wf_uri}") !important;
            background-repeat: no-repeat, no-repeat !important;
            background-position: top 18px right 18px, center 38px !important;
            background-size: 22px 22px, 310px 85px !important;
            border-radius: 12px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: flex-end !important;
            padding: 132px 20px 26px !important;
            cursor: pointer !important;
            transition: background-color .2s, border-color .2s !important;
        }}
        .st-key-dropzone_box [data-testid="stFileUploaderDropzone"]:hover {{
            background-color: #F0EFFF !important;
            border-color: var(--primary) !important;
        }}
        .st-key-dropzone_box [data-testid="stFileUploaderDropzoneInstructions"],
        .st-key-dropzone_box [data-testid="stFileUploaderDropzone"] button {{
            display: none !important;
        }}
        .st-key-dropzone_box [data-testid="stFileUploaderDropzone"]::after {{
            content: "Seret berkas .wav ke sini atau klik untuk memilih";
            font-size: 13px;
            line-height: 1.65;
            color: var(--muted);
            font-weight: 400;
            text-align: center;
            max-width: 260px;
            display: block;
            margin: 0 auto;
        }}

        .file-chip {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 12px 14px;
            margin: 6px 0 8px;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: #FFFFFF;
        }}
        .file-icon {{
            color: var(--primary);
            background: #F0EFFF;
            padding: 8px;
            border-radius: 9px;
            display: grid;
            place-items: center;
            flex-shrink: 0;
        }}
        .file-meta {{
            min-width: 0;
            flex: 1;
            font-size: 12px;
            font-weight: 500;
            color: var(--text);
            overflow-wrap: anywhere;
            font-variant-numeric: tabular-nums;
        }}

        .badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            border-radius: 20px;
            font-size: 10px;
            font-weight: 600;
            padding: 5px 10px;
            white-space: nowrap;
            background: #F0F1F6;
            color: #6B6F85;
            letter-spacing: 0.2px;
        }}
        .status-dot {{
            width: 5px;
            height: 5px;
            border-radius: 50%;
            background: currentColor;
            display: inline-block;
        }}
        .badge.success {{ background: #EDF9F1; color: #15803D; }}
        .badge.error {{ background: #FEF2F2; color: #DC2626; }}
        .badge.warning {{ background: #FFF1E9; color: #A74822; }}
        .badge.neutral {{ background: #E8EDF3; color: #64748B; }}
        .badge.comparison {{ color: var(--primary); background: #E9E6FF; font-size: 9px; padding: 3px 8px; }}

        .sample-label {{
            color: var(--primary);
            font-size: 12px;
            font-weight: 600;
            padding-top: 8px;
            white-space: nowrap;
        }}

        .settings-chips {{
            display: flex;
            flex-wrap: wrap;
            gap: 7px;
            margin: 6px 0 8px;
        }}
        .settings-chips span {{
            border-radius: 6px;
            padding: 6px 9px;
            background: #F4F4FA;
            color: #686781;
            font-size: 11px;
            font-variant-numeric: tabular-nums;
        }}

        [class*="st-key-btn_link_"] button,
        .st-key-btn_accordion button,
        .st-key-btn_reset button {{
            background: transparent !important;
            border: 0 !important;
            box-shadow: none !important;
            padding: 2px 0 !important;
            min-height: 28px !important;
            color: var(--primary) !important;
            font-size: 12px !important;
            font-weight: 600 !important;
        }}
        .st-key-btn_accordion button {{
            color: var(--text) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 14px !important;
            font-weight: 700 !important;
            justify-content: space-between !important;
            width: 100% !important;
        }}
        [class*="st-key-btn_link_"] button:hover,
        .st-key-btn_reset button:hover {{
            text-decoration: underline !important;
            background: transparent !important;
        }}

        .st-key-btn_classify button,
        .st-key-btn_eval button,
        .st-key-btn_retain button,
        .st-key-btn_unlock button {{
            border-radius: 30px !important;
            padding: 12px 22px !important;
            min-height: 48px !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            transition: all .2s ease !important;
        }}
        .st-key-btn_classify button[data-testid="stBaseButton-primary"]:not(:disabled),
        .st-key-btn_eval button[data-testid="stBaseButton-primary"]:not(:disabled),
        .st-key-btn_retain button[data-testid="stBaseButton-primary"]:not(:disabled),
        .st-key-btn_unlock button[data-testid="stBaseButton-primary"]:not(:disabled) {{
            background: var(--primary) !important;
            border: 0 !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(79, 70, 229, 0.22) !important;
        }}
        .st-key-btn_classify button[data-testid="stBaseButton-primary"]:not(:disabled):hover,
        .st-key-btn_eval button[data-testid="stBaseButton-primary"]:not(:disabled):hover,
        .st-key-btn_retain button[data-testid="stBaseButton-primary"]:not(:disabled):hover,
        .st-key-btn_unlock button[data-testid="stBaseButton-primary"]:not(:disabled):hover {{
            background: var(--primary-hover) !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.28) !important;
        }}
        .st-key-btn_classify button:disabled,
        .st-key-btn_retain button:disabled {{
            background: #EAECF2 !important;
            color: #8A8FA3 !important;
            border: 0 !important;
            box-shadow: none !important;
        }}

        .empty-result {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 26px;
            min-height: 410px;
            text-align: center;
        }}
        .empty-result p {{
            color: var(--muted);
            font-size: 13px;
            max-width: 270px;
            line-height: 1.8;
            margin: 0;
        }}
        .empty-illustration {{
            position: relative;
            width: 180px;
            height: 160px;
            display: grid;
            place-items: center;
        }}
        .empty-ring {{
            position: absolute;
            width: 148px;
            height: 148px;
            border: 1px dashed #D8D3F1;
            border-radius: 50%;
            transform: rotate(12deg);
        }}
        .empty-wave {{
            width: 106px;
            height: 106px;
            display: grid;
            place-items: center;
            border-radius: 28px;
            color: #A29BCD;
            background: #EFECFA;
            transform: rotate(-8deg);
            box-shadow: 0 8px 22px rgba(113, 105, 165, 0.08);
        }}
        .empty-note {{
            position: absolute;
            bottom: 13px;
            right: 6px;
            background: #FFF1E9;
            color: #CE8F78;
            border: 4px solid #FCFBFF;
            border-radius: 15px;
            width: 51px;
            height: 51px;
            display: grid;
            place-items: center;
            transform: rotate(10deg);
        }}

        .instrument-result {{
            display: flex;
            align-items: center;
            gap: 22px;
            padding: 4px 2px 14px;
        }}
        .instrument-circle {{
            width: 80px;
            height: 80px;
            border-radius: 50%;
            display: grid;
            place-items: center;
            box-shadow: 0 0 0 7px rgba(255, 255, 255, 0.6);
            flex-shrink: 0;
        }}
        .instrument-result .inst-name {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 32px;
            font-weight: 700;
            letter-spacing: -1px;
            line-height: 1.2;
            margin: 8px 0 0;
            color: var(--text);
        }}
        .muted-note {{
            font-size: 12px;
            color: var(--muted);
            line-height: 1.6;
            margin: 6px 0 0;
        }}

        .small-scores {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin: 12px 0 22px;
        }}
        .score-label {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 8px;
            gap: 8px;
        }}
        .score-label > span {{
            color: var(--muted);
            font-size: 12px;
        }}
        .score-label strong {{
            font-size: 19px;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.5px;
            font-weight: 600;
            color: var(--text);
        }}
        .score-label small {{
            font-size: 12px;
            margin-left: 2px;
        }}
        .score-track {{
            height: 7px;
            background: #E9E8F5;
            border-radius: 20px;
            position: relative;
        }}
        .score-fill {{
            height: 100%;
            border-radius: 20px;
            background: linear-gradient(90deg, #7C74F2, #4F46E5);
        }}
        .score-hero .score-track {{
            height: 13px;
        }}
        .score-hero .score-label > span {{
            font-size: 14px;
            font-weight: 600;
            color: #33304D;
        }}
        .score-hero .score-label strong {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 36px;
            color: var(--primary);
            line-height: 1.25;
        }}
        .score-hero .score-label small {{
            font-size: 20px;
        }}
        .threshold-marker {{
            position: absolute;
            top: -4px;
            height: 21px;
            width: 3px;
            background: var(--coral);
            border-radius: 3px;
        }}
        .threshold-marker:before {{
            content: '';
            position: absolute;
            top: -4px;
            left: -3px;
            border-left: 4.5px solid transparent;
            border-right: 4.5px solid transparent;
            border-top: 5px solid var(--coral);
        }}
        .threshold-caption {{
            margin-top: 9px;
            color: #B95044;
            font-size: 10px;
            font-weight: 500;
            white-space: nowrap;
        }}
        .detail-chips {{
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            margin-top: 16px;
        }}
        .detail-chips > span {{
            font-size: 11px;
            color: var(--muted);
            background: rgba(255,255,255,0.75);
            border: 1px solid #E9E7F3;
            border-radius: 6px;
            padding: 5px 9px;
            font-variant-numeric: tabular-nums;
        }}
        .retain-divider {{
            border-top: 1px solid #E5E1F2;
            margin: 22px 0 16px;
            padding-top: 18px;
        }}
        .retain-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14px;
            font-weight: 700;
            margin: 0 0 10px;
            color: var(--text);
        }}

        .table-scroll {{
            overflow-x: auto;
        }}
        table.make-table {{
            width: 100%;
            border-collapse: collapse;
            font-variant-numeric: tabular-nums;
            text-align: left;
            font-size: 12px;
        }}
        table.make-table th {{
            color: #6B6F85;
            font-weight: 500;
            font-size: 11px;
            background: #F8F9FC;
            padding: 13px 14px;
            white-space: nowrap;
        }}
        table.make-table th:first-child {{ border-radius: 8px 0 0 8px; }}
        table.make-table th:last-child {{ border-radius: 0 8px 8px 0; }}
        table.make-table td {{
            padding: 15px 14px;
            border-bottom: 1px solid #F0F0F6;
            white-space: nowrap;
            color: #2A2942;
        }}
        table.make-table tbody tr:last-child td {{
            border-bottom: 0;
        }}
        table.make-table.num-right th:not(:first-child),
        table.make-table.num-right td:not(:first-child) {{
            text-align: right;
        }}
        table.make-table tr.macro-row td {{
            background: #F4F2FF;
            color: #514A87;
            font-weight: 600;
        }}
        table.make-table tr.macro-row td:first-child {{
            border-radius: 8px 0 0 8px;
        }}
        table.make-table tr.macro-row td:last-child {{
            border-radius: 0 8px 8px 0;
        }}
        .instrument-label {{
            display: inline-flex;
            align-items: center;
            gap: 9px;
        }}
        .instrument-label i {{
            width: 7px;
            height: 7px;
            border-radius: 100%;
            display: inline-block;
        }}

        .scenario-fields {{
            display: grid;
            grid-template-columns: 1.3fr 1fr .75fr 1.4fr .6fr;
            gap: 16px;
            margin-top: 18px;
        }}
        .locked-field {{
            min-width: 0;
        }}
        .locked-label {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 5px;
            font-size: 11px;
            font-weight: 600;
            margin-bottom: 8px;
            min-height: 24px;
            color: var(--text);
        }}
        .locked-box {{
            width: 100%;
            border: 1px solid #E8E9F1;
            border-radius: 9px;
            padding: 11px 12px;
            font-size: 11px;
            background: #F6F7FA;
            color: #76798D;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .compared-values {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 5px;
            min-height: 40px;
            padding: 7px;
            border: 1px solid #D9D3FA;
            border-radius: 9px;
            background: #F1EFFF;
        }}
        .compared-values span {{
            font-size: 10px;
            color: #5F51B9;
            padding: 3px 6px;
            background: rgba(255,255,255,0.75);
            border-radius: 4px;
            font-weight: 500;
        }}
        .eval-footer-divider {{
            border-top: 1px solid var(--border);
            margin: 22px 0 18px;
        }}
        .inline-facts {{
            display: flex;
            gap: 26px;
            font-size: 12px;
            color: var(--muted);
            flex-wrap: wrap;
        }}
        .inline-facts strong {{
            font-weight: 600;
            color: #37364E;
            margin-left: 6px;
            font-variant-numeric: tabular-nums;
        }}

        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin: 22px 0;
        }}
        .metric-card {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 4px 12px rgba(20, 19, 43, 0.02);
        }}
        .metric-card.hero {{
            border-color: #DCD8FB;
            background: #FCFBFF;
        }}
        .metric-card > span {{
            font-size: 12px;
            color: var(--muted);
            display: block;
        }}
        .metric-card strong {{
            display: block;
            margin-top: 12px;
            font-size: 34px;
            letter-spacing: -1px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            color: var(--text);
        }}
        .metric-card.hero strong {{
            color: var(--primary);
        }}
        .metric-line {{
            height: 3px;
            border-radius: 5px;
            margin-top: 16px;
            width: 44px;
        }}
        .line-0 {{ background: #A9A1F7; }}
        .line-1 {{ background: #A6D9CD; }}
        .line-2 {{ background: #F7B2A8; }}

        table.confusion-grid {{
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
            font-variant-numeric: tabular-nums;
        }}
        table.confusion-grid th {{
            background: none;
            color: #6B6F85;
            font-weight: 500;
            font-size: 10px;
            padding: 6px 4px;
            text-align: center;
            line-height: 1.4;
        }}
        table.confusion-grid th:first-child {{
            width: 100px;
            text-align: left;
        }}
        table.confusion-grid td {{
            padding: 4px;
            border: 0;
            font-size: 11px;
        }}
        table.confusion-grid td:first-child {{
            color: #2A2942;
            font-weight: 500;
            font-size: 12px;
            padding-left: 0;
        }}
        table.confusion-grid td > span.cell-tile {{
            display: grid;
            place-items: center;
            background: #F5F6FA;
            border-radius: 7px;
            height: 40px;
            color: #797E94;
            font-variant-numeric: tabular-nums;
        }}
        table.confusion-grid td > span.cell-tile.diagonal {{
            background: #E4E0FC;
            color: #6657B8;
            font-weight: 600;
        }}

        .illustration-warning {{
            padding: 12px 16px;
            border-radius: 12px;
            border: 1px solid #F7C5AF;
            background: #FFF5EF;
            margin-bottom: 18px;
        }}

        .stSelectbox > div > div, .stNumberInput > div > div > input {{
            border-radius: 10px !important;
            border-color: #E1E3ED !important;
            font-size: 13px !important;
        }}

        @media (max-width: 1050px) {{
            .stMainBlockContainer, [data-testid="stMainBlockContainer"] {{
                padding: 0 20px 36px !important;
            }}
            .scenario-fields {{
                grid-template-columns: 1fr 1fr;
            }}
            .metrics-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    if "pending_peran" in st.session_state:
        st.session_state["peran_radio"] = st.session_state.pop("pending_peran")
    with st.sidebar:
        st.markdown("**Masuk sebagai**")
        peran_pilih = st.radio("Peran", ["Pengguna", "Peneliti"], label_visibility="collapsed", key="peran_radio")
        peran = "Pengguna"
        if peran_pilih == "Peneliti":
            kode = st.text_input("Kode akses Peneliti", type="password", key="kode_peneliti_sidebar")
            if KODE_BAWAAN:
                st.warning(
                    "Kode akses masih bawaan. Atur CBR_KODE_PENELITI (variabel lingkungan atau "
                    "Secrets di Streamlit Cloud) sebelum aplikasi dipakai bersama."
                )
            if hmac.compare_digest(kode.encode(), KODE_PENELITI.encode()):
                peran = "Peneliti"
                st.session_state["peneliti_inline_ok"] = True
            elif st.session_state.get("peneliti_inline_ok"):
                peran = "Peneliti"
            else:
                st.caption("Masukkan kode akses untuk membuka fungsi Peneliti.")
        else:
            st.session_state["peneliti_inline_ok"] = False
        st.caption(f"Peran aktif: {peran}")
    return peran


def render_header():
    if "halaman_aktif" not in st.session_state:
        st.session_state["halaman_aktif"] = "Klasifikasi"

    with st.container(key="top_header"):
        col_brand, col_nav = st.columns([1.6, 1], vertical_alignment="center")
        with col_brand:
            st.markdown(
                f"""
                <div class="brand-wrap">
                    <span class="brand-icon">{svg_icon("wave", 26, 1.8)}</span>
                    <div>
                        <div class="brand-title">Sistem Klasifikasi Instrumen Musik</div>
                        <p class="brand-sub">CBR + Template Matching</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_nav:
            with st.container(key="nav_pill", horizontal=True, horizontal_alignment="right"):
                aktif = st.session_state["halaman_aktif"]
                if st.button(
                    "Klasifikasi",
                    type="primary" if aktif == "Klasifikasi" else "secondary",
                    key="nav_klasifikasi",
                ):
                    st.session_state["halaman_aktif"] = "Klasifikasi"
                    st.rerun()
                if st.button(
                    "Evaluasi Kinerja",
                    type="primary" if aktif == "Evaluasi Kinerja" else "secondary",
                    key="nav_evaluasi",
                ):
                    st.session_state["halaman_aktif"] = "Evaluasi Kinerja"
                    st.rerun()


def score_bar_html(label, val_pct, color=None, threshold=None, hero=False):
    val_str = f"{val_pct:.1f}".replace(".", ",")
    track_fill = f"width:{min(max(val_pct, 0.0), 100.0):.2f}%;"
    if color:
        track_fill += f"background:{color};"
    th_html = ""
    cap_html = ""
    if threshold is not None:
        th_pos = min(max(threshold * 100.0, 0.0), 100.0)
        th_html = f'<span class="threshold-marker" style="left:{th_pos:.1f}%"></span>'
        cap_pos = min(th_pos, 78.0)
        cap_html = (
            f'<div class="threshold-caption" style="margin-left:{cap_pos:.1f}%">'
            f'Threshold {angka(threshold, 2)}</div>'
        )
    cls_hero = " score-hero" if hero else ""
    return (
        f'<div class="score{cls_hero}">'
        f'  <div class="score-label">'
        f'    <span>{html.escape(label)}</span>'
        f'    <strong>{val_str}<small>%</small></strong>'
        f'  </div>'
        f'  <div class="score-track"><div class="score-fill" style="{track_fill}"></div>{th_html}</div>'
        f'  {cap_html}'
        f'</div>'
    )


def inisialisasi_pengaturan(daftar_konf):
    if "konf_aktif" not in st.session_state or st.session_state["konf_aktif"] not in daftar_konf:
        konf_awal = konf_bawaan(daftar_konf)
        t_b, m_b, th_b, n_b = bawaan()
        st.session_state["konf_aktif"] = konf_awal
        st.session_state["teknik_aktif"] = t_b
        st.session_state["metode_aktif"] = m_b
        st.session_state["theta_aktif"] = float(th_b)
        st.session_state["n_aktif"] = int(n_b)
    if "pengaturan_terbuka" not in st.session_state:
        st.session_state["pengaturan_terbuka"] = False


def render_klasifikasi(S: Sistem, peran: str):
    daftar_konf = [k for k in NAMA_KONF if k in S.basis]
    inisialisasi_pengaturan(daftar_konf)
    contoh_list = daftar_contoh()

    st.markdown('<div class="page-title">Klasifikasi</div>', unsafe_allow_html=True)
    kiri, kanan = st.columns([1, 1.12], gap="large")

    berkas_bytes = None
    berkas_nama = None
    berkas_valid = False
    pesan_berkas = None

    with kiri:
        with st.container(border=True, key="card_upload"):
            st.markdown(
                '<div class="card-heading"><div class="card-title">Unggah Berkas Audio</div>'
                '<span class="section-number">01</span></div>',
                unsafe_allow_html=True,
            )
            with st.container(key="dropzone_box"):
                unggah = st.file_uploader(
                    "Unggah berkas .wav",
                    type=None,
                    label_visibility="collapsed",
                    key="uploader_wav",
                )

            contoh_pilih = "Pilih berkas contoh"
            if contoh_list:          # berkas contoh hanya ada bila data/contoh atau data/audio tersedia
                c_lbl, c_sel, _c_gap = st.columns([0.9, 1.15, 0.35], vertical_alignment="center")
                with c_lbl:
                    st.markdown('<div class="sample-label">Gunakan berkas contoh</div>', unsafe_allow_html=True)
                with c_sel:
                    opsi_contoh = ["Pilih berkas contoh"] + contoh_list
                    contoh_pilih = st.selectbox(
                        "Pilih berkas contoh",
                        opsi_contoh,
                        label_visibility="collapsed",
                        key="select_contoh",
                    )

            if unggah is not None:
                berkas_bytes = unggah.getvalue()
                berkas_nama = Path(unggah.name).name
            elif contoh_pilih != "Pilih berkas contoh":
                p_contoh = path_contoh(contoh_pilih)
                if p_contoh is not None:
                    berkas_bytes = p_contoh.read_bytes()
                    berkas_nama = contoh_pilih

            kunci_berkas = (None if berkas_bytes is None
                            else hashlib.sha256(berkas_bytes).hexdigest() + ":" + berkas_nama)
            if st.session_state.get("kunci_berkas") != kunci_berkas:
                st.session_state["kunci_berkas"] = kunci_berkas
                st.session_state.pop("hasil", None)
                st.session_state.pop("tersimpan", None)

            if berkas_bytes is not None and berkas_nama is not None:
                dur, pesan_berkas = validasi_berkas(kunci_berkas, berkas_bytes, berkas_nama)
                if pesan_berkas is None:
                    berkas_valid = True
                    st.markdown(
                        f"""
                        <div class="file-chip">
                            <span class="file-icon">{svg_icon("wave", 18)}</span>
                            <div class="file-meta">{html.escape(berkas_nama)} · {angka(dur, 1)} detik · mono</div>
                            <span class="badge success">VALID</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.audio(berkas_bytes, format="audio/wav")
                else:
                    st.markdown(
                        f"""
                        <div class="file-chip">
                            <span class="file-icon">{svg_icon("wave", 18)}</span>
                            <div class="file-meta">{html.escape(berkas_nama)}</div>
                            <span class="badge error">TIDAK VALID</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.error(pesan_berkas)

        with st.container(border=True, key="card_settings"):
            terbuka = st.session_state["pengaturan_terbuka"]
            ikon_chev = "⌃" if terbuka else "⌄"
            with st.container(key="btn_accordion"):
                if st.button(f"Pengaturan lanjutan   {ikon_chev}", key="toggle_adv", width="stretch"):
                    st.session_state["pengaturan_terbuka"] = not terbuka
                    st.rerun()

            if not st.session_state["pengaturan_terbuka"]:
                konf_cur = st.session_state["konf_aktif"]
                tek_cur = st.session_state["teknik_aktif"]
                met_cur = st.session_state["metode_aktif"]
                th_cur = st.session_state["theta_aktif"]
                n_cur = st.session_state["n_aktif"]
                chips = [
                    NAMA_KONF[konf_cur],
                    NAMA_TEKNIK[tek_cur],
                    NAMA_METODE[met_cur] if tek_cur == "gabungan" else "Tunggal",
                    f"Threshold {angka(th_cur, 2)}",
                    f"Nilai N {n_cur}",
                ]
                chips_html = "".join(f"<span>{html.escape(c)}</span>" for c in chips)
                st.markdown(f'<div class="settings-chips">{chips_html}</div>', unsafe_allow_html=True)
                with st.container(key="btn_link_edit_settings"):
                    if st.button("Ubah pengaturan", key="open_adv"):
                        st.session_state["pengaturan_terbuka"] = True
                        st.rerun()
            else:
                konf_baru = st.radio(
                    "Konfigurasi fitur",
                    daftar_konf,
                    index=daftar_konf.index(st.session_state["konf_aktif"]),
                    format_func=NAMA_KONF.get,
                    key="radio_konf_klasifikasi",
                )
                if konf_baru != st.session_state["konf_aktif"]:
                    t_b, m_b, th_b, n_b = bawaan()
                    st.session_state["konf_aktif"] = konf_baru
                    st.session_state["teknik_aktif"] = t_b
                    st.session_state["metode_aktif"] = m_b
                    st.session_state["theta_aktif"] = float(th_b)
                    st.session_state["n_aktif"] = int(n_b)
                    st.rerun()

                teknik_list = list(NAMA_TEKNIK)
                teknik_baru = st.selectbox(
                    "Teknik retrieval",
                    teknik_list,
                    index=teknik_list.index(st.session_state["teknik_aktif"]),
                    format_func=NAMA_TEKNIK.get,
                    key="sel_teknik_klas",
                )
                metode_list = list(NAMA_METODE)
                metode_baru = st.selectbox(
                    "Metode revise",
                    metode_list,
                    index=metode_list.index(st.session_state["metode_aktif"]),
                    format_func=NAMA_METODE.get,
                    disabled=teknik_baru != "gabungan",
                    key="sel_metode_klas",
                )
                c1, c2 = st.columns(2)
                theta_baru = c1.number_input(
                    "Threshold",
                    0.0,
                    1.0,
                    float(st.session_state["theta_aktif"]),
                    0.01,
                    format="%.2f",
                    key="num_theta_klas",
                )
                n_baru = c2.selectbox(
                    "Nilai N",
                    PILIHAN_N,
                    index=PILIHAN_N.index(st.session_state["n_aktif"]),
                    key="sel_n_klas",
                )
                st.session_state["teknik_aktif"] = teknik_baru
                st.session_state["metode_aktif"] = metode_baru
                st.session_state["theta_aktif"] = float(theta_baru)
                st.session_state["n_aktif"] = int(n_baru)

        with st.container(key="btn_classify"):
            tombol = st.button(
                "Klasifikasikan  →",
                type="primary",
                width="stretch",
                disabled=not berkas_valid,
                key="run_classify_btn",
            )

    with kanan:
        with st.container(border=True, key="card_result"):
            if tombol and berkas_valid and berkas_bytes is not None:
                try:
                    with st.spinner("Mengekstrak fitur dan mencocokkan ke basis kasus..."):
                        h = S.klasifikasi_berkas(
                            berkas_bytes,
                            berkas_nama,
                            st.session_state["konf_aktif"],
                            st.session_state["teknik_aktif"],
                            st.session_state["metode_aktif"],
                            float(st.session_state["theta_aktif"]),
                            int(st.session_state["n_aktif"]),
                        )
                    h["kunci_hasil"] = f"{kunci_berkas}:{h.get('id_hasil')}"
                    st.session_state["hasil"] = h
                    st.session_state["nama"] = berkas_nama
                    st.session_state.pop("tersimpan", None)
                except BerkasTidakValid as e:
                    st.session_state.pop("hasil", None)
                    st.error(str(e))

            h = st.session_state.get("hasil")
            aside_html = (
                f'<span class="badge">{html.escape(konf_pendek(h["konfigurasi"]["konf"]))}</span>'
                if h
                else '<span class="section-number">02</span>'
            )
            st.markdown(
                f'<div class="card-heading"><div class="card-title">Hasil Klasifikasi</div>{aside_html}</div>',
                unsafe_allow_html=True,
            )

            if not h:
                st.markdown(
                    f"""
                    <div class="empty-result">
                        <div class="empty-illustration" aria-hidden="true">
                            <span class="empty-ring"></span>
                            <span class="empty-wave">{svg_icon("wave", 52, 1.5)}</span>
                            <span class="empty-note">{svg_icon("guitar", 22, 1.7)}</span>
                        </div>
                        <p>Unggah berkas .wav lalu klik Klasifikasikan</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                unknown = h["kelas"] == TIDAK_DIKETAHUI
                c_idx = int(h["per_kelas"]["kelas"].argmax())
                cls_color = WARNA_KELAS.get(h["kelas"], "#4F46E5")
                circle_bg = "#E8EDF3" if unknown else f"{cls_color}1F"
                badge_tone = "neutral" if unknown else "success"
                badge_txt = "TIDAK DIKETAHUI" if unknown else "DIKENALI"
                nama_tampil = label_kelas(h["kelas"])
                theta_used = float(h["konfigurasi"]["theta"])
                note_unknown = (
                    f'<p class="muted-note">Skor akhir {angka(h["skor"])} tidak melampaui threshold {angka(theta_used, 2)}.</p>'
                    if unknown
                    else ""
                )

                st.markdown(
                    f"""
                    <div class="instrument-result">
                        <span class="instrument-circle" style="color:{cls_color};background:{circle_bg};">
                            {svg_icon(h["kelas"], 40, 1.6)}
                        </span>
                        <div>
                            <span class="badge {badge_tone}"><span class="status-dot"></span>{badge_txt}</span>
                            <div class="inst-name">{html.escape(nama_tampil)}</div>
                            {note_unknown}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                dtw_pct = float(h["per_kelas"]["dtw"][c_idx]) * 100.0
                konv_pct = float(h["per_kelas"]["konvolusi"][c_idx]) * 100.0
                akhir_pct = float(h["skor"]) * 100.0
                hero_label = (
                    "DTW"
                    if h["konfigurasi"]["teknik"] == "dtw"
                    else ("Konvolusi" if h["konfigurasi"]["teknik"] == "konvolusi" else "Skor Gabungan")
                )
                chips = [
                    f"Waktu proses: {angka(h['waktu'], 2)} detik",
                    f"Konfigurasi: {NAMA_KONF[h['konfigurasi']['konf']]}",
                    f"Teknik: {NAMA_TEKNIK[h['konfigurasi']['teknik']]}",
                    f"Metode: {NAMA_METODE[h['konfigurasi']['metode']]}",
                    f"Nilai N: {h['konfigurasi']['N']}",
                ]
                chips_html = "".join(f"<span>{html.escape(ch)}</span>" for ch in chips)

                st.markdown(
                    f"""
                    <div class="small-scores">
                        {score_bar_html("DTW", dtw_pct, color="#818CF8")}
                        {score_bar_html("Konvolusi", konv_pct, color="#A78BFA")}
                    </div>
                    {score_bar_html(hero_label, akhir_pct, color="#94A3B8" if unknown else None, threshold=theta_used, hero=True)}
                    <div class="detail-chips">{chips_html}</div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Lihat skor per kelas"):
                    rows_pk = []
                    for i, kls in enumerate(KELAS):
                        rows_pk.append(
                            f"<tr>"
                            f'<td><span class="instrument-label"><i style="background:{WARNA_KELAS[kls]}"></i>{label_kelas(kls)}</span></td>'
                            f"<td>{pct(float(h['per_kelas']['dtw'][i]))}</td>"
                            f"<td>{pct(float(h['per_kelas']['konvolusi'][i]))}</td>"
                            f"<td><strong>{pct(float(h['per_kelas']['kelas'][i]))}</strong></td>"
                            f"</tr>"
                        )
                    st.markdown(
                        '<div class="table-scroll"><table class="make-table num-right">'
                        "<thead><tr><th>Kelas</th><th>DTW</th><th>Konvolusi</th><th>Skor Kelas</th></tr></thead>"
                        f'<tbody>{"".join(rows_pk)}</tbody></table></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<div class="retain-divider"><div class="retain-title">Konfirmasi Label Kasus</div></div>', unsafe_allow_html=True)
                if peran == "Peneliti":
                    c_lbl_ret, c_btn_ret = st.columns([1, 1.4], vertical_alignment="bottom")
                    with c_lbl_ret:
                        label_ret = st.selectbox(
                            "Label",
                            KELAS,
                            index=KELAS.index(h["kelas"]) if h["kelas"] in KELAS else 0,
                            format_func=label_kelas,
                            key=f"sel_retain_label_{h.get('kunci_hasil')}",
                        )
                    tersimpan = st.session_state.get("tersimpan")
                    with c_btn_ret:
                        with st.container(key="btn_retain"):
                            if st.button(
                                "Simpan ke Case Base  →",
                                type="primary",
                                width="stretch",
                                disabled=(unknown or tersimpan is not None),
                                key="do_retain_btn",
                            ):
                                try:
                                    id_kasus, dt = S.retain(
                                        h["mfcc"],
                                        h["sc"],
                                        label_ret,
                                        st.session_state["nama"],
                                        peran,
                                        h["kelas"],
                                    )
                                    tersimpan = (
                                        f"Kasus {id_kasus} tersimpan ({dt:.2f} detik). "
                                        f"Jumlah kasus: {S.jumlah_kasus():,}.".replace(",", ".")
                                    )
                                    st.session_state["tersimpan"] = tersimpan
                                    st.rerun()
                                except (PermissionError, ValueError) as e:
                                    st.error(str(e))
                    if tersimpan:
                        st.success(tersimpan)
                    st.markdown(
                        '<p class="muted-note">Hanya kasus berlabel yang dikonfirmasi pengguna yang disimpan. '
                        'Hasil Tidak Diketahui tidak dapat disimpan.</p>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<p class="muted-note">Masuk sebagai <strong>Peneliti</strong> melalui sidebar untuk '
                        'mengonfirmasi dan menyimpan kasus ke Case Base.</p>',
                        unsafe_allow_html=True,
                    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card_history"):
        st.markdown('<div class="card-heading"><div class="card-title">Riwayat Pengujian</div></div>', unsafe_allow_html=True)
        riw = S.db.riwayat(20)
        if not riw:
            st.markdown('<p class="muted-note">Belum ada riwayat pengujian tercatat.</p>', unsafe_allow_html=True)
        else:
            baris_html = []
            for _id, nama_b, konf_b, pred_b, skor_b, _stat, waktu_b, _tgl in riw:
                c_dot = WARNA_KELAS.get(pred_b, "#94A3B8")
                baris_html.append(
                    "<tr>"
                    f"<td><strong>{html.escape(str(nama_b))}</strong></td>"
                    f"<td>{html.escape(konf_pendek(konf_b))}</td>"
                    f'<td><span class="instrument-label"><i style="background:{c_dot}"></i>'
                    f"{html.escape(label_kelas(pred_b))}</span></td>"
                    f"<td><strong>{pct(float(skor_b))}</strong></td>"
                    f"<td>{angka(float(waktu_b), 2)} detik</td>"
                    "</tr>"
                )
            st.markdown(
                '<div class="table-scroll"><table class="make-table">'
                "<thead><tr>"
                "<th>Berkas</th><th>Konfigurasi Fitur</th><th>Kelas Prediksi</th>"
                "<th>Skor Gabungan</th><th>Waktu</th>"
                "</tr></thead>"
                f'<tbody>{"".join(baris_html)}</tbody></table></div>',
                unsafe_allow_html=True,
            )


def muat_data_skenario_contoh(sk_idx, jenis):
    """Hasil tersimpan notebook 04 (hasil_skenario.json) untuk ditampilkan sebelum evaluasi dijalankan."""
    h = hasil_skenario()
    if not h:
        return None
    t = h["terpilih"]
    sumber_validasi = "Data tersimpan (hasil_skenario.json, data validasi)"
    if sk_idx == 3:
        s4 = h.get("skenario4", {})
        perbandingan = []
        for k in s4:
            d = s4[k]["validasi"] if (jenis == "validasi" and "validasi" in s4[k]) else s4[k]
            perbandingan.append((konf_pendek(k), d))
        utama = dict(perbandingan).get(konf_pendek(t.get("konfigurasi", "gabungan")), {})
        return {"utama": utama, "perbandingan": perbandingan,
                "sumber": f"Data tersimpan (hasil_skenario.json, data {jenis})"}
    if sk_idx == 0:
        s1 = h.get("skenario1", {})
        perbandingan = [(NAMA_TEKNIK[x], s1[x]) for x in NAMA_TEKNIK if x in s1]
        return {"utama": s1.get(t["teknik"], {}), "perbandingan": perbandingan,
                "sumber": sumber_validasi + ", tanpa threshold"}
    if sk_idx == 1:
        s2 = h.get("skenario2", {})
        perbandingan = []
        for k, v in s2.items():
            met, th = k.rsplit("_", 1)
            perbandingan.append((f"{NAMA_METODE.get(met, met)}, θ = {th.replace('.', ',')}", v))
        return {"utama": s2.get(f"{t['metode']}_{t['theta']:.2f}", {}), "perbandingan": perbandingan,
                "sumber": sumber_validasi}
    if sk_idx == 2:
        s3 = h.get("skenario3", {})
        perbandingan = [(f"N = {k}", v) for k, v in s3.items()]
        return {"utama": s3.get(str(t["N"]), {}), "perbandingan": perbandingan, "sumber": sumber_validasi}
    return None


def jalankan_evaluasi_skenario(S: Sistem, folder: Path, sk_idx: int, jenis: str, konf_ada, params: dict):
    S.retain_aktif = False
    try:
        perbandingan = []
        utama = None
        konf_utama = params["konf"]
        teknik_u = params["teknik"]
        metode_u = params["metode"]
        theta_u = params["theta"]
        n_u = params["N"]

        def eval_satu(konf, tek, met, th, n):
            p = folder / f"{jenis}_{konf}.npz"
            r = muat_retrieve(str(p), p.stat().st_mtime)
            pred = C.prediksi(r, tek, met, float(th), int(n))
            m = C.metrik(list(r["keluarga"]), list(pred), list(r["sumber"]))
            m["waktu_retrieve_rata"] = float(r["waktu"].mean()) if "waktu" in r else 0.0
            return m

        if sk_idx == 0:
            for tek in ["dtw", "konvolusi", "gabungan"]:
                mm = eval_satu(konf_utama, tek, metode_u, theta_u, n_u)
                perbandingan.append((NAMA_TEKNIK[tek], mm))
                if tek == "gabungan":
                    utama = mm
        elif sk_idx == 1:
            for met in NAMA_METODE:
                mm = eval_satu(konf_utama, "gabungan", met, theta_u, n_u)
                perbandingan.append((NAMA_METODE[met], mm))
                if met == metode_u:
                    utama = mm
        elif sk_idx == 2:
            for nn in PILIHAN_N:
                mm = eval_satu(konf_utama, teknik_u, metode_u, theta_u, nn)
                perbandingan.append((f"N = {nn}", mm))
                if nn == n_u:
                    utama = mm
        else:
            for k in konf_ada:
                mm = eval_satu(k, teknik_u, metode_u, theta_u, n_u)
                perbandingan.append((konf_pendek(k), mm))
                if k == konf_utama:
                    utama = mm

        if utama is None and perbandingan:
            utama = perbandingan[-1][1]

        konf_db = dict(
            konf=konf_utama,
            teknik=teknik_u,
            metode=metode_u,
            theta=float(theta_u),
            N=int(n_u),
        )
        S.db.simpan_evaluasi(
            konf_db,
            jenis,
            [(k, None, p, rc) for k, p, rc in zip(KELAS, utama["presisi"], utama["recall"])]
            + [("Rata-rata Makro", utama["akurasi"], utama["presisi_makro"], utama["recall_makro"])],
        )
        return {"utama": utama, "perbandingan": perbandingan, "sumber": None}
    finally:
        S.retain_aktif = True


def render_evaluasi(S: Sistem, peran: str):
    if not boleh_evaluasi(peran):
        st.markdown('<div class="page-title">Evaluasi Kinerja</div>', unsafe_allow_html=True)
        with st.container(border=True, key="card_lock"):
            st.markdown(
                '<div class="card-heading"><div class="card-title">Akses Peneliti Diperlukan</div>'
                '<span class="badge warning">TERBATAS</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="muted-note" style="margin-bottom:16px;">Halaman Evaluasi Kinerja hanya tersedia untuk peran '
                '<strong>Peneliti</strong>. Masukkan kode akses Peneliti di bawah ini atau ubah peran di sidebar.</p>',
                unsafe_allow_html=True,
            )
            c_in, c_btn = st.columns([2, 1], vertical_alignment="bottom")
            kode_in = c_in.text_input("Kode akses Peneliti", type="password", key="kode_peneliti_inline")
            with c_btn:
                with st.container(key="btn_unlock"):
                    if st.button("Masuk sebagai Peneliti  →", type="primary", width="stretch", key="unlock_btn"):
                        if hmac.compare_digest(kode_in.encode(), KODE_PENELITI.encode()):
                            st.session_state["peneliti_inline_ok"] = True
                            st.session_state["pending_peran"] = "Peneliti"
                            st.rerun()
                        else:
                            st.error("Kode akses Peneliti tidak sesuai.")
        return

    folder = C.MODEL / "retrieve"
    if not folder.exists():
        st.info("Hasil retrieve massal belum tersedia. Jalankan notebook 04_evaluasi_kinerja.ipynb.")
        return

    konf_ada = [k for k in NAMA_KONF if (folder / f"uji_{k}.npz").exists()]
    if not konf_ada:
        st.info("Berkas retrieve uji_*.npz belum tersedia di data/model/retrieve/.")
        return

    c_head, c_tog = st.columns([3, 1], vertical_alignment="center")
    with c_head:
        st.markdown('<div class="page-title" style="margin-bottom:0;">Evaluasi Kinerja</div>', unsafe_allow_html=True)
    with c_tog:
        tampil_contoh = st.toggle("Tampilkan data contoh", value=False, key="eval_sample_toggle")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    with st.container(border=True, key="card_scenario"):
        st.markdown('<div class="card-heading"><div class="card-title">Skenario pengujian</div></div>', unsafe_allow_html=True)
        c_sk, c_dat = st.columns([2.2, 1], gap="medium")
        with c_sk:
            skenario_pilih = st.selectbox(
                "Skenario pengujian",
                SKENARIO_OPSI,
                index=3,
                label_visibility="collapsed",
                key="eval_scenario_sel",
            )
        with c_dat:
            jenis = st.selectbox(
                "Data",
                ["uji", "validasi"],
                format_func=lambda x: {
                    "uji": "Data uji (1.200 + 100 penolakan)",
                    "validasi": "Data validasi (480 + 100 penolakan)",
                }[x],
                label_visibility="collapsed",
                key="eval_data_sel",
            )

        sk_idx = SKENARIO_OPSI.index(skenario_pilih)
        konf_def = konf_bawaan(konf_ada)
        t_b, m_b, th_b, n_b = bawaan()

        if sk_idx == 4:
            p1, p2, p3, p4, p5 = st.columns([1.2, 1.1, 0.7, 1.3, 0.7], gap="small")
            konf_e = p4.selectbox("Konfigurasi fitur", konf_ada, index=konf_ada.index(konf_def), format_func=NAMA_KONF.get, key="ev_konf")
            teknik_e = p1.selectbox("Teknik retrieval", list(NAMA_TEKNIK), index=list(NAMA_TEKNIK).index(t_b), format_func=NAMA_TEKNIK.get, key="ev_tek")
            metode_e = p2.selectbox("Metode revise", list(NAMA_METODE), index=list(NAMA_METODE).index(m_b), format_func=NAMA_METODE.get, key="ev_met")
            N_e = p3.selectbox("Nilai N", PILIHAN_N, index=PILIHAN_N.index(n_b), key="ev_n")
            theta_e = p5.number_input("Threshold", 0.0, 1.0, float(th_b), 0.01, format="%.2f", key="ev_th")
        else:
            konf_e = "gabungan"
            teknik_e = t_b if sk_idx not in (0, 1) else "gabungan"   # metode revise hanya berlaku untuk gabungan
            metode_e = m_b
            theta_e = -1.0 if sk_idx == 0 else float(th_b)   # Skenario 1 membandingkan teknik tanpa threshold
            N_e = int(n_b)

            varian_map = {
                0: ["DTW saja", "Konvolusi saja", "DTW + Konvolusi"],
                1: list(NAMA_METODE.values()),
                2: ["12", "24", "48", "96"],
                3: [konf_pendek(k) for k in konf_ada],
            }
            nilai_tetap = [
                NAMA_TEKNIK[teknik_e],
                NAMA_METODE[metode_e],
                str(N_e),
                NAMA_KONF[konf_e],
                angka(theta_e, 2) if theta_e >= 0 else "Tanpa threshold",
            ]
            label_kolom = ["Teknik retrieval", "Metode revise", "Nilai N", "Konfigurasi fitur", "Threshold"]
            boxes = []
            for i, lbl in enumerate(label_kolom):
                if i == sk_idx:
                    chips = "".join(f"<span>{html.escape(v)}</span>" for v in varian_map[i])
                    boxes.append(
                        f'<div class="locked-field compared">'
                        f'  <div class="locked-label"><span>{lbl}</span>'
                        f'  <span class="badge comparison">dibandingkan</span></div>'
                        f'  <div class="compared-values">{chips}</div>'
                        f"</div>"
                    )
                else:
                    boxes.append(
                        f'<div class="locked-field">'
                        f'  <div class="locked-label"><span>{lbl}</span></div>'
                        f'  <div class="locked-box">{html.escape(nilai_tetap[i])}</div>'
                        f"</div>"
                    )
            st.markdown(f'<div class="scenario-fields">{"".join(boxes)}</div>', unsafe_allow_html=True)

        st.markdown('<div class="eval-footer-divider"></div>', unsafe_allow_html=True)
        f_info, f_btn, f_rst = st.columns([2.1, 1.2, 0.45], vertical_alignment="center")
        n_uji_str = "1.200 (200 per kelas)" if jenis == "uji" else "480 (80 per kelas)"
        n_basis_str = f"{S.jumlah_kasus():,}".replace(",", ".")
        with f_info:
            st.markdown(
                f"""
                <div class="inline-facts">
                    <span>Data {jenis} <strong>{n_uji_str}</strong></span>
                    <span>Case base <strong>{n_basis_str}</strong></span>
                </div>
                <p class="muted-note" style="margin-top:8px;">Fitur Retain dinonaktifkan selama evaluasi.</p>
                """,
                unsafe_allow_html=True,
            )
        with f_btn:
            with st.container(key="btn_eval"):
                jalan = st.button("Jalankan Evaluasi  →", type="primary", width="stretch", key="run_eval_btn")
        with f_rst:
            with st.container(key="btn_reset"):
                if st.button("Reset", key="reset_eval_btn"):
                    st.session_state.pop("hasil_eval", None)
                    st.rerun()

    kunci_eval = (sk_idx, jenis, konf_e, teknik_e, metode_e, float(theta_e), int(N_e))
    if jalan:
        with st.spinner("Menghitung metrik evaluasi skenario..."):
            res = jalankan_evaluasi_skenario(
                S,
                folder,
                sk_idx,
                jenis,
                konf_ada,
                {"konf": konf_e, "teknik": teknik_e, "metode": metode_e, "theta": theta_e, "N": N_e},
            )
        res["kunci"] = kunci_eval
        st.session_state["hasil_eval"] = res

    eval_data = st.session_state.get("hasil_eval")
    if eval_data is not None and eval_data.get("kunci") != kunci_eval:
        eval_data = None
    if eval_data is None and tampil_contoh:
        eval_data = muat_data_skenario_contoh(sk_idx, jenis)

    m = eval_data["utama"] if eval_data else None
    perbandingan = eval_data["perbandingan"] if eval_data else None
    if eval_data and eval_data.get("sumber"):
        st.markdown(
            f'<div class="illustration-warning"><span class="badge warning">{html.escape(eval_data["sumber"])}</span></div>',
            unsafe_allow_html=True,
        )

    ak_str = pct(m["akurasi"]) if m else "xx,x%"
    pr_str = pct(m["presisi_makro"]) if m else "xx,x%"
    rc_str = pct(m["recall_makro"]) if m else "xx,x%"

    st.markdown(
        f"""
        <div class="metrics-grid">
            <div class="metric-card hero">
                <span>Akurasi</span>
                <strong>{ak_str}</strong>
                <div class="metric-line line-0"></div>
            </div>
            <div class="metric-card">
                <span>Presisi Makro</span>
                <strong>{pr_str}</strong>
                <div class="metric-line line-1"></div>
            </div>
            <div class="metric-card">
                <span>Recall Makro</span>
                <strong>{rc_str}</strong>
                <div class="metric-line line-2"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_pk, col_cm = st.columns([1, 1.32], gap="large")

    with col_pk:
        with st.container(border=True, key="card_per_class"):
            st.markdown('<div class="card-heading"><div class="card-title">Hasil per Kelas</div></div>', unsafe_allow_html=True)
            rows_html = []
            for i, kls in enumerate(KELAS):
                p_val = pct(m["presisi"][i]) if m else "xx,x%"
                r_val = pct(m["recall"][i]) if m else "xx,x%"
                rows_html.append(
                    f"<tr>"
                    f'<td><span class="instrument-label"><i style="background:{WARNA_KELAS[kls]}"></i>{label_kelas(kls)}</span></td>'
                    f"<td>{p_val}</td><td>{r_val}</td>"
                    f"</tr>"
                )
            if m:
                pp_val = pct(m["presisi_penolakan"]) if m.get("presisi_penolakan") is not None else "-"
                rp_val = pct(m["recall_penolakan"]) if m.get("recall_penolakan") is not None else "-"
            else:
                pp_val, rp_val = "xx,x%", "xx,x%"
            rows_html.append(
                f"<tr>"
                f'<td><span class="instrument-label"><i style="background:{WARNA_KELAS[TIDAK_DIKETAHUI]}"></i>Penolakan (TD)</span></td>'
                f"<td>{pp_val}</td><td>{rp_val}</td>"
                f"</tr>"
            )
            rows_html.append(
                f'<tr class="macro-row">'
                f"<td>Rata-rata Makro</td><td>{pr_str}</td><td>{rc_str}</td>"
                f"</tr>"
            )
            st.markdown(
                '<div class="table-scroll"><table class="make-table num-right">'
                "<thead><tr><th>Kelas</th><th>Presisi</th><th>Recall</th></tr></thead>"
                f'<tbody>{"".join(rows_html)}</tbody></table></div>',
                unsafe_allow_html=True,
            )

    with col_cm:
        with st.container(border=True, key="card_confusion"):
            st.markdown('<div class="card-heading"><div class="card-title">Matriks Konfusi</div></div>', unsafe_allow_html=True)
            kolom_cm = [label_kelas(k) for k in KELAS] + ["Tidak Diketahui"]
            th_cm = "".join(f"<th>{html.escape(k)}</th>" for k in kolom_cm)
            body_cm = []
            max_cell = max((max(r) for r in m["matriks"]), default=1) if m else 200
            max_cell = max(max_cell, 1)
            for r_idx, baris_nama in enumerate(BARIS):
                cells = [f"<td>{html.escape(label_kelas(baris_nama))}</td>"]
                for c_idx in range(len(kolom_cm)):
                    diag = r_idx == c_idx
                    if m:
                        val = m["matriks"][r_idx][c_idx]
                        alpha = 0.05 + (val / max_cell) * 0.65
                        text_col = "#FFFFFF" if (diag and alpha > 0.35) else "#37364E"
                        style_attr = f' style="background:rgba(99,102,241,{alpha:.2f});color:{text_col};font-weight:{600 if diag else 500};"'
                        txt = str(val)
                    else:
                        style_attr = ""
                        txt = "n"
                    cls_diag = " diagonal" if diag else ""
                    cells.append(f'<td><span class="cell-tile{cls_diag}"{style_attr}>{txt}</span></td>')
                body_cm.append(f'<tr>{"".join(cells)}</tr>')

            total_data = sum(sum(r) for r in m["matriks"]) if m else (1300 if jenis == "uji" else 580)
            td_count = m["jumlah_tidak_diketahui"] if m else "xx"
            sumber_chips = ""
            if m and m.get("akurasi_per_sumber"):
                s_items = [
                    f"<span>{s.capitalize()}: <strong>{pct(v)}</strong></span>"
                    for s, v in m["akurasi_per_sumber"].items()
                ]
                sumber_chips = f'<div class="detail-chips" style="margin-top:12px;">{"".join(s_items)}</div>'

            st.markdown(
                '<div class="table-scroll"><table class="confusion-grid">'
                f'<thead><tr><th>Aktual \\ Prediksi</th>{th_cm}</tr></thead>'
                f'<tbody>{"".join(body_cm)}</tbody></table></div>'
                f'<p class="muted-note" style="margin-top:14px;">Tidak Diketahui: {td_count} dari {total_data}</p>'
                f"{sumber_chips}",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card_comparison"):
        st.markdown('<div class="card-heading"><div class="card-title">Perbandingan Konfigurasi</div></div>', unsafe_allow_html=True)
        comp_rows = []
        if perbandingan:
            for nama_v, mm in perbandingan:
                wkt = angka(mm.get("waktu_retrieve_rata", 0.0), 2)
                rp_s = pct(mm["recall_penolakan"]) if mm.get("recall_penolakan") is not None else "-"
                comp_rows.append(
                    f"<tr>"
                    f"<td><strong>{html.escape(nama_v)}</strong></td>"
                    f"<td>{pct(mm['akurasi'])}</td>"
                    f"<td>{pct(mm['presisi_makro'])}</td>"
                    f"<td>{pct(mm['recall_makro'])}</td>"
                    f"<td>{rp_s}</td>"
                    f"<td>{wkt}</td>"
                    f"</tr>"
                )
        else:
            default_labels = {
                0: ["DTW saja", "Konvolusi saja", "DTW + Konvolusi"],
                1: list(NAMA_METODE.values()),
                2: ["N = 12", "N = 24", "N = 48", "N = 96"],
                3: [konf_pendek(k) for k in konf_ada],
                4: [konf_pendek(k) for k in konf_ada],
            }[sk_idx]
            for lbl in default_labels:
                comp_rows.append(
                    f"<tr><td>{html.escape(lbl)}</td><td>xx,x%</td><td>xx,x%</td><td>xx,x%</td><td>xx,x%</td><td>x,x</td></tr>"
                )

        st.markdown(
            '<div class="table-scroll"><table class="make-table num-right">'
            "<thead><tr>"
            "<th>Konfigurasi</th><th>Akurasi</th><th>Presisi Makro</th>"
            "<th>Recall Makro</th><th>Recall Penolakan</th><th>Waktu per kasus (detik)</th>"
            "</tr></thead>"
            f'<tbody>{"".join(comp_rows)}</tbody></table></div>',
            unsafe_allow_html=True,
        )


def main():
    inject_styles()
    peran = render_sidebar()
    render_header()

    if not C.ada_npz(C.MODEL / "basis_gabungan.npz"):
        st.error("Basis kasus belum dibangun. Jalankan notebook 02_ekstraksi_fitur_dan_template.ipynb terlebih dahulu.")
        st.stop()

    S = muat_sistem()
    if st.session_state["halaman_aktif"] == "Klasifikasi":
        render_klasifikasi(S, peran)
    else:
        render_evaluasi(S, peran)


if __name__ == "__main__":
    main()
