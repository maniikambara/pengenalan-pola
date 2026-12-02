"""Aplikasi web Sistem Klasifikasi Instrumen Musik (subbab 3.3.6).

Antarmuka memakai Streamlit (pustaka pendukung). Seluruh proses inti dipanggil
dari modul cbr_core.
"""
import hashlib
import hmac
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import cbr_core as C
from cbr_core import KELAS, TIDAK_DIKETAHUI, BerkasTidakValid, Sistem, boleh_evaluasi

st.set_page_config(page_title="Klasifikasi Instrumen Musik (CBR + Template Matching)", layout="wide")
KODE_PENELITI = os.environ.get("CBR_KODE_PENELITI", "peneliti")
KODE_BAWAAN = "CBR_KODE_PENELITI" not in os.environ
NAMA_KONF = C.NAMA_KONFIGURASI
NAMA_TEKNIK = C.TEKNIK
NAMA_METODE = C.METODE
PILIHAN_N = [12, 24, 48, 96]


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def angka(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


@st.cache_resource
def muat_sistem():
    return Sistem(C.ROOT)


def bawaan(konf):
    """Pengaturan terpilih dari data validasi: konfigurasi optimal atau pengaturan Bab IV laporan."""
    p = C.MODEL / "hasil_skenario.json"
    if p.exists():
        with open(p) as f:
            h = json.load(f)
        t = h["optimal"]["terpilih"] if konf == "optimal" and h.get("optimal") else h["terpilih"]
        return t["teknik"], t["metode"], t["theta"], t["N"]
    return "gabungan", "overall", 0.70, 48


st.markdown("### Sistem Klasifikasi Instrumen Musik (CBR + Template Matching)")
with st.sidebar:
    st.markdown("**Masuk sebagai**")
    peran = st.radio("Peran", ["Pengguna", "Peneliti"], label_visibility="collapsed")
    if peran == "Peneliti":
        kode = st.text_input("Kode akses Peneliti", type="password")
        if KODE_BAWAAN:
            st.warning("Kode akses masih bawaan. Atur variabel lingkungan CBR_KODE_PENELITI sebelum aplikasi dipakai bersama.")
        if not hmac.compare_digest(kode.encode(), KODE_PENELITI.encode()):
            st.caption("Masukkan kode akses untuk membuka fungsi Peneliti.")
            peran = "Pengguna"
    st.caption(f"Peran aktif: {peran}")

if not (C.MODEL / "basis_gabungan.npz").exists():
    st.error("Basis kasus belum dibangun. Jalankan notebook 02_ekstraksi_fitur_dan_template.ipynb terlebih dahulu.")
    st.stop()

S = muat_sistem()
halaman = ["Klasifikasi"] + (["Evaluasi Kinerja"] if boleh_evaluasi(peran) else [])
tab = st.tabs(halaman)

with tab[0]:
    daftar_konf = [k for k in NAMA_KONF if k in S.basis]
    kiri, kanan = st.columns([1, 1.25])
    with kiri:
        st.markdown("**1. Unggah Berkas Audio**")
        unggah = st.file_uploader("Berkas .wav monofonik, 4 detik", type=None)
        kunci_berkas = None if unggah is None else hashlib.sha256(unggah.getvalue()).hexdigest() + unggah.name
        if st.session_state.get("kunci_berkas") != kunci_berkas:   # berkas berganti: hasil lama tidak berlaku
            st.session_state["kunci_berkas"] = kunci_berkas
            st.session_state.pop("hasil", None)
            st.session_state.pop("tersimpan", None)
        st.markdown("**2. Pengaturan Klasifikasi**")
        konf = st.selectbox("Konfigurasi fitur", daftar_konf,
                            index=daftar_konf.index("optimal" if "optimal" in daftar_konf else "gabungan"),
                            format_func=NAMA_KONF.get)
        t_b, m_b, th_b, n_b = bawaan(konf)
        teknik = st.selectbox("Teknik retrieval", list(NAMA_TEKNIK), index=list(NAMA_TEKNIK).index(t_b),
                              format_func=NAMA_TEKNIK.get)
        metode = st.selectbox("Metode revise", list(NAMA_METODE), index=list(NAMA_METODE).index(m_b),
                              format_func=NAMA_METODE.get, disabled=teknik != "gabungan")
        c1, c2 = st.columns(2)
        theta = c1.number_input("Threshold", 0.0, 1.0, float(th_b), 0.01, format="%.2f", key=f"theta_{konf}")
        N = c2.selectbox("Nilai N", PILIHAN_N, index=PILIHAN_N.index(n_b), key=f"n_{konf}")
        tombol = st.button("Klasifikasikan", type="primary", width="stretch")
    with kanan:
        st.markdown("**3. Hasil Klasifikasi**")
        if tombol and unggah is None:
            st.warning("Pilih berkas audio terlebih dahulu.")
        if tombol and unggah is not None:
            nama = Path(unggah.name).name
            try:
                with st.spinner("Memproses..."):
                    h = S.klasifikasi_berkas(unggah.getvalue(), nama, konf, teknik, metode, float(theta), int(N))
                st.session_state["hasil"] = h; st.session_state["nama"] = nama
                st.session_state.pop("tersimpan", None)
                st.success("Berkas valid: format .wav, monofonik, durasi sesuai.")
            except BerkasTidakValid as e:
                st.session_state.pop("hasil", None)
                st.error(str(e))
        h = st.session_state.get("hasil")
        if h:
            c = int(h["per_kelas"]["kelas"].argmax())
            if h["kelas"] == TIDAK_DIKETAHUI:
                st.markdown(f"### {TIDAK_DIKETAHUI}")
                st.caption(f"Skor akhir {angka(h['skor'])} tidak melampaui threshold {angka(h['konfigurasi']['theta'], 2)}.")
            else:
                st.markdown(f"### {h['kelas'].capitalize()}")
            tabel = pd.DataFrame({"Keterangan": ["Konfigurasi fitur", "Teknik retrieval", "Metode revise",
                                                 "Skor DTW", "Skor konvolusi", "Skor akhir", "Waktu proses"],
                                  "Nilai": [NAMA_KONF[h["konfigurasi"]["konf"]], NAMA_TEKNIK[h["konfigurasi"]["teknik"]],
                                            NAMA_METODE[h["konfigurasi"]["metode"]],
                                            angka(h['per_kelas']['dtw'][c]), angka(h['per_kelas']['konvolusi'][c]),
                                            angka(h['skor']), angka(h['waktu'], 2) + " detik"]})
            st.dataframe(tabel, hide_index=True, width="stretch")
            st.markdown("Skor per kelas")
            st.dataframe(pd.DataFrame({"Kelas": KELAS, "DTW": [angka(v) for v in h["per_kelas"]["dtw"]],
                                       "Konvolusi": [angka(v) for v in h["per_kelas"]["konvolusi"]],
                                       "Skor kelas": [angka(v) for v in h["per_kelas"]["kelas"]]}),
                         hide_index=True, width="stretch")
            if peran == "Peneliti":
                label = st.selectbox("Konfirmasi label", KELAS,
                                     index=KELAS.index(h["kelas"]) if h["kelas"] in KELAS else 0)
                tersimpan = st.session_state.get("tersimpan")
                if st.button("Simpan ke Case Base", disabled=h["kelas"] == TIDAK_DIKETAHUI or tersimpan is not None):
                    try:
                        id_kasus, dt = S.retain(h["mfcc"], h["sc"], label, st.session_state["nama"], peran, h["kelas"])
                        tersimpan = f"Kasus {id_kasus} tersimpan ({dt:.2f} detik). Jumlah kasus: {S.jumlah_kasus()}."
                        st.session_state["tersimpan"] = tersimpan
                        st.rerun()
                    except (PermissionError, ValueError) as e:
                        st.error(str(e))
                if tersimpan:
                    st.success(tersimpan)
    st.markdown("**4. Riwayat Pengujian**")
    riw = S.db.riwayat(20)
    if riw:
        tabel_riw = pd.DataFrame(riw, columns=["ID", "Berkas", "Konfigurasi", "Prediksi", "Skor", "Status",
                                               "Waktu (s)", "Tanggal"])
        tabel_riw["Skor"] = tabel_riw["Skor"].map(angka)
        tabel_riw["Waktu (s)"] = tabel_riw["Waktu (s)"].map(lambda x: angka(x, 2))
        st.dataframe(tabel_riw, hide_index=True,
                     width="stretch")

if len(tab) > 1:
    with tab[1]:
        folder = C.MODEL / "retrieve"
        if not folder.exists():
            st.info("Hasil retrieve massal belum tersedia. Jalankan notebook 04_evaluasi_kinerja.ipynb.")
            st.stop()
        konf_ada = [k for k in NAMA_KONF if (folder / f"uji_{k}.npz").exists()]
        kiri, kanan = st.columns([1, 2.4])
        with kiri:
            st.markdown("**1. Pengaturan Evaluasi**")
            jenis = st.selectbox("Data", ["uji", "validasi"], format_func=lambda x: {"uji": "Data uji (1.200 + 100)",
                                                                                      "validasi": "Data validasi (480 + 100)"}[x])
            konf_e = st.selectbox("Konfigurasi fitur ", konf_ada,
                                  index=konf_ada.index("optimal" if "optimal" in konf_ada else "gabungan"),
                                  format_func=NAMA_KONF.get)
            t_b, m_b, th_b, n_b = bawaan(konf_e)
            teknik_e = st.selectbox("Teknik retrieval ", list(NAMA_TEKNIK), index=list(NAMA_TEKNIK).index(t_b),
                                    format_func=NAMA_TEKNIK.get)
            metode_e = st.selectbox("Metode revise ", list(NAMA_METODE), index=list(NAMA_METODE).index(m_b),
                                    format_func=NAMA_METODE.get)
            theta_e = st.number_input("Threshold ", 0.0, 1.0, float(th_b), 0.01, format="%.2f", key=f"theta_e_{konf_e}")
            N_e = st.selectbox("Nilai N ", PILIHAN_N, index=PILIHAN_N.index(n_b), key=f"n_e_{konf_e}")
            jalan = st.button("Jalankan Evaluasi", type="primary", width="stretch")
            st.caption("Fungsi retain dinonaktifkan selama evaluasi.")
        if jalan:
            S.retain_aktif = False
            try:
                z = np.load(folder / f"{jenis}_{konf_e}.npz"); r = {k: z[k] for k in z.files}
                pred = C.prediksi(r, teknik_e, metode_e, float(theta_e), int(N_e))
                m = C.metrik(list(r["keluarga"]), list(pred), list(r["sumber"]))
            finally:
                S.retain_aktif = True
            konf_db = dict(konf=konf_e, teknik=teknik_e, metode=metode_e, theta=float(theta_e), N=int(N_e))
            S.db.simpan_evaluasi(konf_db, jenis, [(k, None, p, rc) for k, p, rc in zip(KELAS, m["presisi"], m["recall"])]
                                 + [("Rata-rata Makro", m["akurasi"], m["presisi_makro"], m["recall_makro"])])
            with kanan:
                st.markdown("**2. Hasil per Kelas**")
                baris = [[k.capitalize(), "-", pct(p), pct(rc)] for k, p, rc in zip(KELAS, m["presisi"], m["recall"])]
                baris += [["Tidak Diketahui (penolakan)", "-",
                           pct(m['presisi_penolakan']) if m["presisi_penolakan"] is not None else "-",
                           pct(m['recall_penolakan'])],
                          ["Tingkat Penolakan Keliru", pct(m['tingkat_penolakan_keliru']), "-", "-"],
                          ["Rata-rata Makro", pct(m['akurasi']), pct(m['presisi_makro']), pct(m['recall_makro'])]]
                st.dataframe(pd.DataFrame(baris, columns=["Kelas", "Akurasi", "Presisi", "Recall"]), hide_index=True,
                             width="stretch")
                a, b = st.columns([2.6, 1])
                a.markdown("**3. Matriks Konfusi** (baris: kelas aktual, kolom: prediksi, TD: Tidak Diketahui)")
                a.dataframe(pd.DataFrame(m["matriks"], index=C.BARIS, columns=KELAS + ["TD"]),
                            width="stretch")
                b.markdown("**4. Akurasi per Sumber**")
                b.dataframe(pd.DataFrame({"Sumber": list(m["akurasi_per_sumber"]),
                                          "Akurasi": [pct(v) for v in m["akurasi_per_sumber"].values()]}),
                            hide_index=True, width="stretch")
                st.markdown("**5. Perbandingan Konfigurasi Fitur**")
                baris = []
                for k in konf_ada:
                    z = np.load(folder / f"{jenis}_{k}.npz"); r = {x: z[x] for x in z.files}
                    mm = C.metrik(list(r["keluarga"]), list(C.prediksi(r, teknik_e, metode_e, float(theta_e),
                                                                                       int(N_e))), list(r["sumber"]))
                    baris.append([NAMA_KONF[k], pct(mm['akurasi']), pct(mm['presisi_makro']),
                                  pct(mm['recall_makro']), pct(mm['recall_penolakan'])])
                st.dataframe(pd.DataFrame(baris, columns=["Fitur", "Akurasi", "Presisi", "Recall", "Recall penolakan"]),
                             hide_index=True, width="stretch")
