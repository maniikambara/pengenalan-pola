"""Inti Sistem Klasifikasi Instrumen Musik berbasis CBR dan template matching (laporan tahap lanjut).

Modul ini adalah satu-satunya sumber logika. Notebook 01 sampai 04 dan aplikasi Streamlit
(app.py) hanya memanggil fungsi di sini.

Sesuai NF8, proses inti ditulis sendiri: FFT radix-2, filter mel, DCT, MFCC, Spectral Contrast,
DTW, DBA dan templat kelas, konvolusi (korelasi silang ternormalisasi), reuse, revise, dan retain.
numpy hanya dipakai sebagai struktur larik dan operasi aritmetika dasar per elemen.

Susunan modul:
  1. Konfigurasi dan jalur data
  2. Preprocessing dan validasi audio (subbab 3.1.4, F1)
  3. Ekstraksi fitur MFCC dan Spectral Contrast (F2)
  4. DTW dan DBA (persamaan 7 dan 8)
  5. Templat kelas dan penyusunan kasus (F3)
  6. Retrieve, reuse, dan revise (F4 sampai F6)
  7. Basis data SQLite (ERD, tujuh entitas)
  8. Sistem terpadu: klasifikasi, retain, hak akses (F7, F9)
  9. Metrik evaluasi (F8)
 10. Tahapan offline: persiapan data, pembangunan basis kasus, retrieve massal, skenario,
     pengujian non-fungsional, black box, analisis, grafik
"""
import csv
import io
import json
import os
import random
import re
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 1. Konfigurasi dan jalur data
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("CBR_ROOT", Path(__file__).resolve().parent))
DATA = ROOT / "data"
AUDIO = DATA / "audio"
MODEL = DATA / "model"
RAW = DATA / "raw"
LAPORAN = DATA / "laporan"
# Dataset sumber selalu dicari di folder project (bukan di CBR_ROOT), kecuali NSYNTH_DIR diatur.
NSYNTH = Path(os.environ.get("NSYNTH_DIR", Path(__file__).resolve().parent / "data" / "nsynth-train.jsonwav"))
URL_NSYNTH = "http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-{}.jsonwav.tar.gz"

SEED = 42
KELAS = ["keyboard", "mallet", "guitar", "flute", "bass", "reed"]
PENOLAKAN = ["brass", "organ", "string", "synth_lead"]
SUMBER = ["acoustic", "electronic", "synthetic"]
PER_KELAS, PER_PENOLAKAN = 1000, 50
TIDAK_DIKETAHUI = "Tidak Diketahui"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jumlah_proses(maks=8):
    """Jumlah proses paralel: satu lebih sedikit dari jumlah inti CPU, paling banyak `maks`.

    Setiap proses retrieve memuat seluruh basis kasus (sekitar 300 MB), sehingga jumlahnya dibatasi.
    """
    return max(1, min(maks, (os.cpu_count() or 2) - 1))


# Berkas model di atas 90 MB disimpan dalam beberapa bagian (basis_x.npz.001, .002, ...) agar muat
# di GitHub (batas 100 MB per berkas) untuk deploy Streamlit Community Cloud. Isinya identik byte demi byte.
BATAS_BAGIAN = 90 * 1024 * 1024


def _bagian_npz(path):
    path = Path(path)
    return sorted(path.parent.glob(path.name + ".[0-9][0-9][0-9]"))


def ada_npz(path):
    """Apakah berkas .npz tersedia, utuh atau terpecah."""
    return Path(path).exists() or bool(_bagian_npz(path))


def simpan_npz(path, **larik):
    """np.savez, lalu dipecah per 90 MB bila lebih besar. Bagian lama dan berkas utuh lama dihapus."""
    path = Path(path)
    buf = io.BytesIO()
    np.savez(buf, **larik)
    isi = buf.getvalue()
    for lama in _bagian_npz(path):
        lama.unlink()
    if len(isi) <= BATAS_BAGIAN:
        path.write_bytes(isi)
        return [path]
    if path.exists():
        path.unlink()
    hasil = []
    for i in range(0, len(isi), BATAS_BAGIAN):
        bagian = path.with_name(f"{path.name}.{i // BATAS_BAGIAN + 1:03d}")
        bagian.write_bytes(isi[i:i + BATAS_BAGIAN])
        hasil.append(bagian)
    return hasil


def muat_npz(path):
    """np.load untuk berkas utuh atau berkas yang dipecah oleh simpan_npz."""
    path = Path(path)
    if path.exists():
        return np.load(path)
    bagian = _bagian_npz(path)
    if not bagian:
        raise FileNotFoundError(path)
    return np.load(io.BytesIO(b"".join(b.read_bytes() for b in bagian)))


# ---------------------------------------------------------------------------
# 2. Preprocessing dan validasi audio (F1, subbab 3.1.4)
# ---------------------------------------------------------------------------
SR = 16000
DURASI = 4.0
N_SAMPEL = int(SR * DURASI)          # 64.000 sampel
TOLERANSI = 0.5                      # detik
UKURAN_MAKS = 5 * 1024 * 1024        # 5 MB


class BerkasTidakValid(Exception):
    """Dilempar bila berkas tidak memenuhi syarat F1."""


def baca_wav(data: bytes, nama: str = "berkas.wav"):
    """Membaca byte berkas WAV PCM dan mengembalikan (sinyal float, laju sampel).

    Pembacaan berkas memakai modul wave bawaan Python (fungsi pendukung).
    """
    if not nama.lower().endswith(".wav"):
        raise BerkasTidakValid("Format berkas tidak didukung. Gunakan berkas .wav.")
    if len(data) > UKURAN_MAKS:
        raise BerkasTidakValid("Ukuran berkas melebihi 5 MB.")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise BerkasTidakValid("Berkas rusak: header RIFF/WAVE tidak ditemukan.")
    try:
        with wave.open(io.BytesIO(data)) as w:
            kanal, lebar, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            mentah = w.readframes(n)
    except (wave.Error, EOFError, ValueError) as e:
        raise BerkasTidakValid(f"Berkas rusak atau tidak dapat dibaca ({e}).")
    if kanal != 1:
        raise BerkasTidakValid(f"Berkas harus monofonik, berkas ini memiliki {kanal} kanal.")
    if lebar == 2:
        x = np.frombuffer(mentah, dtype="<i2").astype(np.float64) / 32768.0
    elif lebar == 4:
        x = np.frombuffer(mentah, dtype="<i4").astype(np.float64) / 2147483648.0
    elif lebar == 1:
        x = (np.frombuffer(mentah, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise BerkasTidakValid("Kedalaman bit tidak didukung.")
    if len(x) < n or n == 0:
        raise BerkasTidakValid("Berkas rusak: data audio terpotong atau kosong.")
    durasi = n / sr
    if abs(durasi - DURASI) > TOLERANSI + 1e-9:
        raise BerkasTidakValid(f"Durasi {durasi:.2f} detik".replace(".", ",") + " di luar rentang 3,5 sampai 4,5 detik.")
    return x, sr


def ubah_laju_sampel(x, sr_asal, sr_tujuan=SR):
    """Konversi laju sampel dengan interpolasi linear.

    Bila laju turun, sinyal lebih dulu dihaluskan dengan rata-rata bergerak
    agar komponen di atas frekuensi Nyquist baru teredam.
    """
    if sr_asal == sr_tujuan:
        return x
    if sr_asal > sr_tujuan:
        lebar = int(round(sr_asal / sr_tujuan))
        if lebar > 1:
            kumulatif = np.concatenate(([0.0], np.cumsum(x)))
            x = (kumulatif[lebar:] - kumulatif[:-lebar]) / lebar
    n_baru = int(round(len(x) * sr_tujuan / sr_asal))
    posisi = np.arange(n_baru) * (sr_asal / sr_tujuan)
    kiri = np.floor(posisi).astype(int)
    kiri = np.minimum(kiri, len(x) - 2)
    bobot = posisi - kiri
    return x[kiri] * (1 - bobot) + x[kiri + 1] * bobot


def seragamkan_durasi(x, n=N_SAMPEL):
    """Padding nol atau pemotongan sehingga panjang tepat 64.000 sampel."""
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x))])


def normalisasi_amplitudo(x):
    puncak = np.max(np.abs(x))
    return x / puncak if puncak > 0 else x


def praproses(data: bytes, nama: str = "berkas.wav"):
    x, sr = baca_wav(data, nama)
    x = ubah_laju_sampel(x, sr)
    x = seragamkan_durasi(x)
    return normalisasi_amplitudo(x)


# ---------------------------------------------------------------------------
# 3. Ekstraksi fitur MFCC dan Spectral Contrast (F2, subbab 3.3.4)
# ---------------------------------------------------------------------------
N_FFT = 1024
HOP = 256
PAD = N_FFT // 2
N_MEL = 128
N_MFCC = 30
BATAS_SC = [0, 100, 200, 400, 800, 1600, 3200, 8000]   # tujuh sub-pita
ALPHA = 0.02
EPS = 1e-10


def jendela_hann(n=N_FFT):
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)


def framing(x):
    """Padding refleksi 512 sampel di kedua tepi lalu potong per 1.024 sampel, geser 256.

    Jumlah frame T = 1 + floor(64.000 / 256) = 251.
    """
    kiri = x[1:PAD + 1][::-1]
    kanan = x[-PAD - 1:-1][::-1]
    xp = np.concatenate([kiri, x, kanan])
    T = 1 + (len(xp) - N_FFT) // HOP
    indeks = np.arange(T)[:, None] * HOP + np.arange(N_FFT)[None, :]
    return xp[indeks]


def _indeks_bit_terbalik(n):
    bit = int(np.log2(n))
    hasil = np.zeros(n, dtype=int)
    for i in range(n):
        b, r = i, 0
        for _ in range(bit):
            r = (r << 1) | (b & 1)
            b >>= 1
        hasil[i] = r
    return hasil


_BITREV = _indeks_bit_terbalik(N_FFT)


def fft_radix2(frame):
    """FFT radix-2 Cooley-Tukey iteratif untuk banyak frame sekaligus.

    frame: larik (F, N) dengan N pangkat dua. Mengembalikan larik kompleks (F, N).
    """
    F, N = frame.shape
    urutan = _BITREV if N == N_FFT else _indeks_bit_terbalik(N)
    x = frame[:, urutan].astype(np.complex128)
    m = 2
    while m <= N:
        setengah = m // 2
        k = np.arange(setengah)
        faktor = np.cos(2 * np.pi * k / m) - 1j * np.sin(2 * np.pi * k / m)
        blok = x.reshape(F, N // m, m)
        genap = blok[:, :, :setengah]
        ganjil = blok[:, :, setengah:] * faktor
        x = np.concatenate([genap + ganjil, genap - ganjil], axis=2).reshape(F, N)
        m *= 2
    return x


def dft_langsung(frame):
    """DFT langsung O(N^2), hanya untuk memverifikasi FFT (NF8)."""
    N = frame.shape[1]
    n = np.arange(N)
    sudut = 2 * np.pi * n[:, None] * n[None, :] / N
    re_ = (frame[:, None, :] * np.cos(sudut)[None]).sum(-1)
    im = -(frame[:, None, :] * np.sin(sudut)[None]).sum(-1)
    return re_ + 1j * im


def spektrum(x):
    """Mengembalikan spektrum magnitudo dan daya (251 x 513)."""
    frame = framing(x) * jendela_hann()
    X = fft_radix2(frame)[:, : N_FFT // 2 + 1]
    mag = np.sqrt(X.real ** 2 + X.imag ** 2)
    return mag, mag ** 2


def hz_ke_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_ke_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def filter_mel(n_mel=N_MEL, sr=SR, n_fft=N_FFT):
    """Matriks 128 filter segitiga (128 x 513) berjarak sama pada skala mel."""
    titik = mel_ke_hz(np.linspace(hz_ke_mel(0.0), hz_ke_mel(sr / 2), n_mel + 2))
    f_bin = np.arange(n_fft // 2 + 1) * sr / n_fft
    bobot = np.zeros((n_mel, len(f_bin)))
    for i in range(n_mel):
        kiri, tengah, kanan = titik[i], titik[i + 1], titik[i + 2]
        naik = (f_bin - kiri) / (tengah - kiri)
        turun = (kanan - f_bin) / (kanan - tengah)
        bobot[i] = np.maximum(0.0, np.minimum(naik, turun))
    return bobot


def matriks_dct(n_koef=N_MFCC, n=N_MEL):
    """Basis DCT-II ortonormal (n_koef x n)."""
    k = np.arange(n_koef)[:, None]
    m = np.arange(n)[None, :]
    basis = np.cos(np.pi * k * (2 * m + 1) / (2 * n)) * np.sqrt(2.0 / n)
    basis[0] *= np.sqrt(0.5)
    return basis


_MEL = filter_mel()
_DCT = matriks_dct()


def mfcc(daya):
    """MFCC 30 x 251 dari spektrum daya 251 x 513."""
    energi_mel = (daya[:, None, :] * _MEL[None, :, :]).sum(-1)       # 251 x 128
    log_mel = np.log(energi_mel + EPS)
    koef = (log_mel[:, None, :] * _DCT[None, :, :]).sum(-1)           # 251 x 30
    return koef.T


def _indeks_subpita(sr=SR, n_fft=N_FFT):
    f_bin = np.arange(n_fft // 2 + 1) * sr / n_fft
    hasil = []
    for b in range(len(BATAS_SC) - 1):
        lo, hi = BATAS_SC[b], BATAS_SC[b + 1]
        if b == len(BATAS_SC) - 2:
            idx = np.where((f_bin >= lo) & (f_bin <= hi))[0]
        else:
            idx = np.where((f_bin >= lo) & (f_bin < hi))[0]
        hasil.append(idx)
    return hasil


_SUBPITA = _indeks_subpita()


def rata_k_ekstrem(nilai, k, terbesar):
    """Rata-rata k nilai terbesar (atau terkecil) pada setiap baris tanpa pengurutan penuh.

    Nilai ekstrem diambil satu per satu dengan maksimum/minimum per baris,
    lalu posisinya ditandai agar tidak terambil lagi.
    """
    sisa = nilai.astype(np.float64).copy()
    pengganti = -np.inf if terbesar else np.inf
    jumlah = np.zeros(len(sisa))
    baris = np.arange(len(sisa))
    for _ in range(k):
        pos = sisa.argmax(axis=1) if terbesar else sisa.argmin(axis=1)
        jumlah += sisa[baris, pos]
        sisa[baris, pos] = pengganti
    return jumlah / k


def spectral_contrast(mag):
    """Spectral Contrast 7 x 251 dari spektrum magnitudo 251 x 513."""
    T = mag.shape[0]
    hasil = np.zeros((len(_SUBPITA), T))
    for b, idx in enumerate(_SUBPITA):
        pita = mag[:, idx]
        k = max(1, int(np.ceil(ALPHA * len(idx))))
        lembah = rata_k_ekstrem(pita, k, terbesar=False)
        puncak = rata_k_ekstrem(pita, k, terbesar=True)
        hasil[b] = np.log(puncak + EPS) - np.log(lembah + EPS)
    return hasil


def ekstrak(x):
    """Mengembalikan dict fitur mentah {'mfcc': 30x251, 'sc': 7x251}."""
    mag, daya = spektrum(x)
    return {"mfcc": mfcc(daya), "sc": spectral_contrast(mag)}


def baca_manifest():
    with open(DATA / "manifest.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ekstrak_satu(path):
    x = praproses(Path(path).read_bytes(), Path(path).name)
    f = ekstrak(x)
    return f["mfcc"].astype(np.float32), f["sc"].astype(np.float32)


def ekstrak_semua(nama, n_proses=None):
    """Ekstraksi fitur mentah semua berkas secara paralel. -> (S,30,251), (S,7,251)."""
    paths = [str(AUDIO / f"{n}.wav") for n in nama]
    n_proses = n_proses or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(n_proses) as ex:
        hasil = list(ex.map(_ekstrak_satu, paths, chunksize=16))
    return np.stack([h[0] for h in hasil]), np.stack([h[1] for h in hasil])


def statistik_normalisasi(mfcc_, sc_):
    """Rata-rata dan simpangan baku populasi per koefisien pada seluruh frame. Masukan: (S, C, T).

    Penjumlahan float32 bergantung pada urutan memori. Agar hasilnya sama, baik fitur baru diekstrak
    maupun dimuat dari fitur_mentah.npz, data selalu disusun seperti keluaran ekstraksi langsung:
    MFCC berurutan per frame (mfcc() mengembalikan transpos, (S, T, C)) dan Spectral Contrast
    berurutan per koefisien ((S, C, T)). Statistik ini identik dengan yang dipakai pada Bab IV.
    """
    stat = {}
    for nama, X, per_frame in [("mfcc", mfcc_, True), ("sc", sc_, False)]:
        Xs = np.ascontiguousarray(X.transpose(0, 2, 1) if per_frame else X)
        sumbu = (0, 1) if per_frame else (0, 2)
        bentuk = (1, 1, -1) if per_frame else (1, -1, 1)
        rata = Xs.mean(axis=sumbu)
        sb = np.sqrt(((Xs - rata.reshape(bentuk)) ** 2).mean(axis=sumbu))
        stat[nama] = (rata.astype(np.float32), sb.astype(np.float32))
    return stat


def normalisasi(X, stat_satu):
    rata, sb = stat_satu
    return (X - rata[..., :, None]) / sb[..., :, None]


# ---------------------------------------------------------------------------
# 4. DTW dan DTW Barycenter Averaging (subbab 2.4, 3.3.4, 3.3.5)
# ---------------------------------------------------------------------------
def jarak_lokal(A, B):
    """Jarak Euclides antar-frame. A: (P, n, C), B: (P, m, C) -> (P, n, m)."""
    P, n, C = A.shape
    m = B.shape[1]
    kuadrat = np.zeros((P, n, m), dtype=np.float32)
    for c in range(C):
        selisih = A[:, :, None, c] - B[:, None, :, c]
        kuadrat += selisih * selisih
    return np.sqrt(kuadrat)


def akumulasi(d):
    """Matriks biaya akumulasi persamaan (7), diisi per anti-diagonal. d: (P, n, m) -> D: (P, n+1, m+1)."""
    P, n, m = d.shape
    D = np.full((P, n + 1, m + 1), np.inf, dtype=np.float32)
    D[:, 0, 0] = 0.0
    for s in range(2, n + m + 1):
        i = np.arange(max(1, s - m), min(n, s - 1) + 1)
        j = s - i
        terkecil = np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
        D[:, i, j] = d[:, i - 1, j - 1] + terkecil
    return D


def jalur(D):
    """Penelusuran balik jalur warping optimal untuk setiap pasangan.

    Mengembalikan list berisi larik (L, 2) pasangan indeks (i, j) berbasis nol.
    """
    P, n1, m1 = D.shape
    n, m = n1 - 1, m1 - 1
    i = np.full(P, n); j = np.full(P, m)
    langkah = [np.stack([i - 1, j - 1], 1)]
    aktif = (i > 1) | (j > 1)
    p = np.arange(P)
    while aktif.any():
        diag = D[p, i - 1, j - 1]
        atas = D[p, i - 1, j]
        kiri = D[p, i, j - 1]
        pilih_ = np.argmin(np.stack([diag, atas, kiri], 1), 1)
        pilih_ = np.where(i == 1, 2, np.where(j == 1, 1, pilih_))
        di = np.where(pilih_ == 2, 0, 1)
        dj = np.where(pilih_ == 1, 0, 1)
        i = np.where(aktif, i - di, i)
        j = np.where(aktif, j - dj, j)
        langkah.append(np.where(aktif[:, None], np.stack([i - 1, j - 1], 1), -1))
        aktif = (i > 1) | (j > 1)
    tumpuk = np.stack(langkah[::-1], 1)          # (P, L, 2)
    return [t[t[:, 0] >= 0] for t in tumpuk]


def dtw(A, B, dengan_jalur=False):
    """Biaya DTW D(n, m) untuk P pasangan, opsional beserta jalurnya."""
    D = akumulasi(jarak_lokal(A, B))
    biaya = D[:, -1, -1].astype(np.float64)
    return (biaya, jalur(D)) if dengan_jalur else biaya


def skor_dtw(biaya, n, m):
    """Persamaan (8): s = 1 / (1 + D(n, m) / (n + m))."""
    return 1.0 / (1.0 + biaya / (n + m))


def selaraskan(sampel, acuan, ukuran_batch=64):
    """Menyelaraskan setiap sampel (S, T, C) ke acuan (T', C).

    Mengembalikan biaya per sampel dan jalur per sampel; jalur berisi
    pasangan (indeks frame sampel, indeks frame acuan).
    """
    biaya, semua_jalur = [], []
    for a in range(0, len(sampel), ukuran_batch):
        A = sampel[a:a + ukuran_batch]
        B = np.repeat(acuan[None], len(A), 0)
        b, j = dtw(A, B, dengan_jalur=True)
        biaya.append(b); semua_jalur.extend(j)
    return np.concatenate(biaya), semua_jalur


def dba(sampel, seed=SEED, iterasi_maks=10, toleransi=0.01, ukuran_batch=64, log_fn=None):
    """DTW Barycenter Averaging (Petitjean et al., 2011).

    sampel: (S, T, C). Inisialisasi dengan satu sampel acak (seed tetap),
    perbarui maksimal 10 iterasi atau berhenti bila perubahan relatif
    jumlah biaya DTW kurang dari 1%. Panjang barycenter tetap T.
    """
    rng = np.random.default_rng(seed)
    pusat = sampel[rng.integers(len(sampel))].astype(np.float64).copy()
    T, C = pusat.shape
    biaya_lama = None
    for it in range(iterasi_maks):
        biaya, jalur_semua = selaraskan(sampel, pusat.astype(np.float32), ukuran_batch)
        jumlah = np.zeros((T, C)); hitung = np.zeros(T)
        for s, jl in enumerate(jalur_semua):
            np.add.at(jumlah, jl[:, 1], sampel[s][jl[:, 0]])
            np.add.at(hitung, jl[:, 1], 1)
        pusat = jumlah / hitung[:, None]
        total = float(biaya.sum())
        if log_fn:
            log_fn(f"  DBA iterasi {it + 1}: total biaya {total:.1f}")
        if biaya_lama is not None and abs(biaya_lama - total) / biaya_lama < toleransi:
            break
        biaya_lama = total
    return pusat.astype(np.float32), it + 1


# ---------------------------------------------------------------------------
# 5. Templat kelas dan penyusunan kasus (F3, subbab 3.3.4)
# ---------------------------------------------------------------------------
L = 60          # panjang segmen (frame)
K = 3           # jumlah segmen per kasus
KONFIGURASI = {"mfcc": 30, "sc": 7, "gabungan": 37, "optimal": 17}
KONFIGURASI_LAPORAN = ("mfcc", "sc", "gabungan")      # tiga konfigurasi pada Bab III dan IV laporan
NAMA_KONFIGURASI = {"mfcc": "MFCC saja", "sc": "Spectral Contrast saja", "gabungan": "Gabungan (37 dimensi)",
                    "optimal": "Teroptimasi (10 MFCC + SC)"}

# Konfigurasi "optimal" (perbaikan setelah Bab IV, dipilih pada data validasi):
# - 10 koefisien MFCC orde rendah + 7 nilai Spectral Contrast (17 dimensi). Koefisien MFCC orde
#   tinggi lebih banyak membawa informasi nada (pitch) daripada warna bunyi.
# - Tiga segmen pada posisi tetap yang menutup awal, tengah, dan akhir nada, diambil langsung dari
#   urutan fitur tanpa penyelarasan ke barycenter.
# - Vektor ringkas diperkaya (rata-rata, simpangan baku, rata-rata lima fase nada, dan delta),
#   distandarkan dengan statistik basis kasus lalu dinormalkan ke panjang satu.
# - Skor DTW memakai jarak per dimensi: 1 / (1 + D(n, m) / ((n + m) * sqrt(C))).
# - Revise: rata-rata skor DTW dan skor konvolusi (metode "rata"), threshold dikalibrasi pada validasi.
N_MFCC_OPTIMAL = 10
POSISI_OPTIMAL = [0, 95, 191]
FASE = ((0, 10), (10, 40), (40, 100), (100, 190), (190, 251))


def optimal(konfigurasi):
    return konfigurasi == "optimal"


def susun_konfigurasi(fitur_norm, konfigurasi):
    """fitur_norm: dict {'mfcc': (C, T), 'sc': (C, T)} -> larik (T, C)."""
    if konfigurasi == "gabungan":
        return np.concatenate([fitur_norm["mfcc"], fitur_norm["sc"]], 0).T
    if konfigurasi == "optimal":
        return np.concatenate([fitur_norm["mfcc"][:N_MFCC_OPTIMAL], fitur_norm["sc"]], 0).T
    return fitur_norm[konfigurasi].T


def varians_per_frame(sampel, pusat, jalur_semua):
    """v(t): varians antar sampel pada frame barycenter t, dirata-ratakan antarkoefisien."""
    T, C = pusat.shape
    jumlah = np.zeros((T, C)); kuadrat = np.zeros((T, C)); hitung = np.zeros(T)
    for s, jl in enumerate(jalur_semua):
        nilai = sampel[s][jl[:, 0]].astype(np.float64)
        np.add.at(jumlah, jl[:, 1], nilai)
        np.add.at(kuadrat, jl[:, 1], nilai * nilai)
        np.add.at(hitung, jl[:, 1], 1)
    rata = jumlah / hitung[:, None]
    var = kuadrat / hitung[:, None] - rata * rata
    return np.maximum(var, 0).mean(1)


def pilih_segmen(v, panjang=L, jumlah=K):
    """Tiga jendela 60 frame tidak tumpang-tindih dengan rata-rata varians terkecil."""
    kumulatif = np.concatenate([[0.0], np.cumsum(v)])
    rata = (kumulatif[panjang:] - kumulatif[:-panjang]) / panjang      # posisi awal 0..T-L
    T = len(v)

    def masih_muat(posisi):
        """Apakah sisa segmen yang belum dipilih masih dapat ditempatkan."""
        tepi = [-panjang] + sorted(posisi) + [T]
        ruang = sum(max(0, (tepi[i + 1] - tepi[i] - panjang)) // panjang for i in range(len(tepi) - 1))
        return ruang >= jumlah - len(posisi)

    terpilih = []
    sisa = rata.copy()
    while len(terpilih) < jumlah and np.isfinite(sisa).any():
        awal = int(sisa.argmin())                # jendela dengan rata-rata varians terkecil berikutnya
        sisa[awal] = np.inf
        if all(abs(awal - a) >= panjang for a in terpilih) and masih_muat(terpilih + [awal]):
            terpilih.append(awal)
    terpilih.sort()
    return terpilih, [float(rata[a]) for a in terpilih]


def interpolasi(seg, panjang=L):
    """Menyeragamkan segmen (n, C) menjadi (60, C) dengan interpolasi linear."""
    n = len(seg)
    if n == 1:
        return np.repeat(seg, panjang, 0)
    posisi = np.linspace(0, n - 1, panjang)
    kiri = np.minimum(np.floor(posisi).astype(int), n - 2)
    bobot = (posisi - kiri)[:, None]
    return seg[kiri] * (1 - bobot) + seg[kiri + 1] * bobot


def potong_segmen(urutan, jl, posisi):
    """Memotong frame urutan yang berpasangan dengan setiap jendela templat.

    jl: jalur (indeks frame urutan, indeks frame barycenter).
    """
    hasil = []
    for awal in posisi:
        di_jendela = (jl[:, 1] >= awal) & (jl[:, 1] < awal + L)
        idx = jl[di_jendela, 0]
        hasil.append(interpolasi(urutan[idx.min(): idx.max() + 1]))
    return np.stack(hasil).astype(np.float32)          # (3, 60, C)


def potong_tetap(urutan, posisi):
    """Segmen 60 frame pada posisi tetap langsung dari urutan fitur (tanpa penyelarasan). -> (3, 60, C)."""
    return np.stack([urutan[a:a + L] for a in posisi]).astype(np.float32)


def vektor_ringkas(urutan):
    """Rata-rata dan simpangan baku setiap koefisien pada 251 frame (2C nilai)."""
    rata = urutan.mean(0)
    sb = np.sqrt(((urutan - rata) ** 2).mean(0))
    return np.concatenate([rata, sb]).astype(np.float32)


def vektor_kaya_mentah(urutan):
    """Vektor ringkas diperkaya (9C nilai): rata-rata, simpangan baku, rata-rata lima fase nada,
    rata-rata besar delta antarframe, dan rata-rata delta pada 40 frame pertama (attack)."""
    rata = urutan.mean(0)
    sb = np.sqrt(((urutan - rata) ** 2).mean(0))
    delta = urutan[1:] - urutan[:-1]
    bagian = [rata, sb] + [urutan[a:b].mean(0) for a, b in FASE] + [np.abs(delta).mean(0), delta[:40].mean(0)]
    return np.concatenate(bagian).astype(np.float64)


def vektor_kaya(urutan, stat_vektor):
    """Vektor diperkaya yang distandarkan dengan statistik basis kasus lalu dinormalkan ke panjang satu,
    sehingga jarak Euclides pada pra seleksi setara dengan jarak kosinus."""
    rata, sb = stat_vektor
    v = (vektor_kaya_mentah(urutan) - rata) / sb
    return (v / np.sqrt((v * v).sum())).astype(np.float32)


def vektor_kasus(urutan, konfigurasi, stat_vektor=None):
    """Vektor pra seleksi sesuai konfigurasi fitur."""
    return vektor_kaya(urutan, stat_vektor) if optimal(konfigurasi) else vektor_ringkas(urutan)


def bangun_templat(sampel, seed=SEED, log_fn=None):
    """Satu templat kelas: barycenter DBA, posisi tiga segmen, dan variansnya."""
    pusat, n_iter = dba(sampel, seed=seed, log_fn=log_fn)
    _, jalur_semua = selaraskan(sampel, pusat)
    v = varians_per_frame(sampel, pusat, jalur_semua)
    posisi, var_seg = pilih_segmen(v)
    return {"barycenter": pusat, "posisi": posisi, "varians_segmen": var_seg,
            "v": v.astype(np.float32), "iterasi": n_iter}, jalur_semua


def bangun_templat_optimal(sampel):
    """Templat kelas konfigurasi optimal: rata-rata urutan kelas, varians per frame, dan posisi tetap."""
    pusat = sampel.astype(np.float64).mean(0)
    v = sampel.astype(np.float64).var(0).mean(1)
    var_seg = [float(v[a:a + L].mean()) for a in POSISI_OPTIMAL]
    return {"barycenter": pusat.astype(np.float32), "posisi": list(POSISI_OPTIMAL), "varians_segmen": var_seg,
            "v": v.astype(np.float32), "iterasi": 0}


def segmen_terhadap_templat(urutan_banyak, templat, konfigurasi=None):
    """Menyelaraskan banyak urutan (S, T, C) ke barycenter lalu memotong segmennya.

    Pada konfigurasi optimal segmen dipotong langsung pada posisi templat tanpa penyelarasan.
    """
    if optimal(konfigurasi):
        return np.stack([potong_tetap(u, templat["posisi"]) for u in urutan_banyak])
    _, jalur_semua = selaraskan(urutan_banyak, templat["barycenter"])
    return np.stack([potong_segmen(u, jl, templat["posisi"])
                     for u, jl in zip(urutan_banyak, jalur_semua)])


# ---------------------------------------------------------------------------
# 6. Retrieve, reuse, dan revise (F4 sampai F6, subbab 3.3.5)
# ---------------------------------------------------------------------------
TEKNIK = {"dtw": "DTW saja", "konvolusi": "Konvolusi saja", "gabungan": "DTW + Konvolusi"}
METODE = {"overall": "Overall Pick", "highest": "Highest Pick", "rata": "Rata-rata DTW + Konvolusi"}


def praseleksi(vq, basis_vektor, basis_label, N, kecuali=None):
    """Retrieve tahap 1: N/6 kasus terdekat per kelas menurut jarak Euclides (pers. 6)."""
    selisih = basis_vektor - vq[None]
    jarak = np.sqrt((selisih * selisih).sum(1))
    if kecuali is not None:
        jarak[kecuali] = np.inf
    per_kelas = N // len(KELAS)
    terpilih = []
    for k in range(len(KELAS)):
        idx = np.where(basis_label == k)[0]
        sisa = jarak[idx].copy()
        for _ in range(min(per_kelas, len(idx))):     # ambil terdekat satu per satu
            j = int(sisa.argmin())
            terpilih.append(int(idx[j]))
            sisa[j] = np.inf
    return np.array(terpilih), jarak


def segmen_kueri(kueri, templat_per_kelas, tanpa_penyelarasan=False):
    """Menyelaraskan kueri (T, C) ke barycenter setiap kelas dan memotong segmennya.

    Mengembalikan (6, 3, 60, C): segmen kueri pada posisi templat tiap kelas. Bila
    tanpa_penyelarasan, segmen dipotong langsung pada posisi templat (konfigurasi optimal).
    """
    if tanpa_penyelarasan:
        return np.stack([potong_tetap(kueri, t["posisi"]) for t in templat_per_kelas])
    pusat = np.stack([t["barycenter"] for t in templat_per_kelas])
    A = np.repeat(kueri[None], len(pusat), 0)
    _, jalur_semua = dtw(A, pusat, dengan_jalur=True)
    return np.stack([potong_segmen(kueri, jl, t["posisi"])
                     for jl, t in zip(jalur_semua, templat_per_kelas)])


def skor_dtw_kasus(seg_kueri_kelas, seg_kasus, per_dimensi=False):
    """Skor DTW N kasus: rata-rata tiga segmen (persamaan 8 dan 11).

    seg_kueri_kelas: (N, 3, 60, C) segmen kueri pada templat kelas kasus j.
    seg_kasus: (N, 3, 60, C). per_dimensi: jarak dibagi akar C (konfigurasi optimal).
    """
    Nk = len(seg_kasus); C = seg_kasus.shape[-1]
    A = seg_kueri_kelas.reshape(Nk * K, L, C)
    B = seg_kasus.reshape(Nk * K, L, C)
    biaya = dtw(A, B)
    if per_dimensi:
        biaya = biaya / np.sqrt(C)
    return skor_dtw(biaya, L, L).reshape(Nk, K).mean(1)


def skor_konvolusi_kasus(kueri, seg_kasus):
    """Skor konvolusi N kasus: korelasi silang ternormalisasi (pers. 9, 10, 11).

    kueri: (T, C) utuh. seg_kasus: (N, 3, 60, C). Segmen digeser u = 0..T-L.
    """
    T, C = kueri.shape
    geser = np.arange(T - L + 1)[:, None] + np.arange(L)[None, :]
    jendela = kueri[geser]                                         # (192, 60, C)
    jendela = jendela - jendela.mean(axis=(1, 2), keepdims=True)
    norma_j = np.sqrt((jendela * jendela).sum(axis=(1, 2)))       # (192,)
    W = seg_kasus - seg_kasus.mean(axis=(2, 3), keepdims=True)    # (N, 3, 60, C)
    norma_w = np.sqrt((W * W).sum(axis=(2, 3)))                   # (N, 3)
    hasil = np.zeros(seg_kasus.shape[:2])
    for j in range(len(seg_kasus)):
        for k in range(K):
            pembilang = (jendela * W[j, k][None]).sum(axis=(1, 2))   # (192,)
            gamma = pembilang / (norma_j * norma_w[j, k] + 1e-12)
            hasil[j, k] = (gamma.max() + 1.0) / 2.0
    return hasil.mean(1)


def retrieve(kueri, vq, basis, templat_per_kelas, N, kecuali=None, optimal=False):
    """Retrieve tahap 1 dan 2. Mengembalikan indeks kasus, label, skor DTW, skor konvolusi."""
    idx, _ = praseleksi(vq, basis["vektor"], basis["label"], N, kecuali)
    seg_q = segmen_kueri(kueri, templat_per_kelas, tanpa_penyelarasan=optimal)   # (6, 3, 60, C)
    label = basis["label"][idx]
    s_dtw = skor_dtw_kasus(seg_q[label], basis["segmen"][idx], per_dimensi=optimal)
    s_konv = skor_konvolusi_kasus(kueri, basis["segmen"][idx])
    return idx, label, s_dtw, s_konv


def revise(label, s_dtw, s_konv, teknik="gabungan", metode="overall", theta=0.70):
    """Reuse dan revise (F5, F6). Mengembalikan (kelas, skor akhir, skor per kelas)."""
    n = len(KELAS)
    S_dtw = np.array([s_dtw[label == c].max() if (label == c).any() else 0.0 for c in range(n)])
    S_konv = np.array([s_konv[label == c].max() if (label == c).any() else 0.0 for c in range(n)])
    if teknik == "dtw":
        skor_kelas = S_dtw
    elif teknik == "konvolusi":
        skor_kelas = S_konv
    elif metode == "highest":
        skor_kelas = np.maximum(S_dtw, S_konv)       # sama dengan maksimum 2N skor
    elif metode == "rata":
        skor_kelas = (S_dtw + S_konv) / 2            # rata-rata kedua teknik tanpa syarat threshold
    else:
        sepakat = (S_dtw > theta) & (S_konv > theta)
        skor_kelas = np.where(sepakat, (S_dtw + S_konv) / 2, np.maximum(S_dtw, S_konv))
    c = int(np.argmax(skor_kelas))
    skor = float(skor_kelas[c])
    kelas = KELAS[c] if skor > theta else TIDAK_DIKETAHUI
    return kelas, skor, {"dtw": S_dtw, "konvolusi": S_konv, "kelas": skor_kelas}


# ---------------------------------------------------------------------------
# 7. Basis data SQLite (tujuh entitas ERD, subbab 3.3.3)
# ---------------------------------------------------------------------------
SKEMA = """
CREATE TABLE IF NOT EXISTS kasus_audio (id_kasus TEXT PRIMARY KEY, nama_berkas TEXT, jenis_kasus TEXT,
    label TEXT, sumber_bunyi TEXT, status_label TEXT, dibuat TEXT);
CREATE TABLE IF NOT EXISTS templat_kelas (id_templat INTEGER PRIMARY KEY AUTOINCREMENT, kelas TEXT,
    konfigurasi TEXT, posisi_segmen TEXT, panjang_segmen INTEGER, varians_segmen TEXT, iterasi_dba INTEGER);
CREATE TABLE IF NOT EXISTS fitur_kasus (id_fitur INTEGER PRIMARY KEY AUTOINCREMENT, id_kasus TEXT,
    konfigurasi TEXT, id_templat INTEGER, dimensi INTEGER, berkas_npz TEXT,
    FOREIGN KEY(id_kasus) REFERENCES kasus_audio(id_kasus), FOREIGN KEY(id_templat) REFERENCES templat_kelas(id_templat));
CREATE TABLE IF NOT EXISTS konfigurasi_pengujian (id_konfigurasi INTEGER PRIMARY KEY AUTOINCREMENT,
    konfigurasi_fitur TEXT, teknik TEXT, metode_revise TEXT, n_pembanding INTEGER, threshold REAL, jenis_data TEXT,
    UNIQUE(konfigurasi_fitur, teknik, metode_revise, n_pembanding, threshold, jenis_data));
CREATE TABLE IF NOT EXISTS hasil_klasifikasi (id_hasil INTEGER PRIMARY KEY AUTOINCREMENT, id_konfigurasi INTEGER,
    nama_berkas TEXT, kelas_prediksi TEXT, skor_dtw REAL, skor_konvolusi REAL, skor_akhir REAL, status TEXT,
    waktu_proses REAL, dibuat TEXT, FOREIGN KEY(id_konfigurasi) REFERENCES konfigurasi_pengujian(id_konfigurasi));
CREATE TABLE IF NOT EXISTS detail_retrieve (id_detail INTEGER PRIMARY KEY AUTOINCREMENT, id_hasil INTEGER,
    id_kasus TEXT, peringkat INTEGER, skor_dtw REAL, skor_konvolusi REAL,
    FOREIGN KEY(id_hasil) REFERENCES hasil_klasifikasi(id_hasil));
CREATE TABLE IF NOT EXISTS evaluasi_kinerja (id_evaluasi INTEGER PRIMARY KEY AUTOINCREMENT, id_konfigurasi INTEGER,
    kelas TEXT, akurasi REAL, presisi REAL, recall REAL, dibuat TEXT,
    FOREIGN KEY(id_konfigurasi) REFERENCES konfigurasi_pengujian(id_konfigurasi));
"""


def skor_peringkat(s_dtw, s_konv, konf):
    """Skor per kasus pembanding sesuai teknik dan metode revise yang dipakai (untuk peringkat DetailRetrieve)."""
    if konf["teknik"] == "dtw":
        return s_dtw
    if konf["teknik"] == "konvolusi":
        return s_konv
    if konf["metode"] == "highest":
        return np.maximum(s_dtw, s_konv)
    if konf["metode"] == "rata":
        return (s_dtw + s_konv) / 2
    sepakat = (s_dtw > konf["theta"]) & (s_konv > konf["theta"])
    return np.where(sepakat, (s_dtw + s_konv) / 2, np.maximum(s_dtw, s_konv))


class BasisData:
    def __init__(self, path):
        self.path = str(path)
        self.kunci = threading.Lock()
        with self._koneksi() as c:
            c.executescript(SKEMA)

    def _koneksi(self):
        return sqlite3.connect(self.path, timeout=30)

    @staticmethod
    def _waktu():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def id_konfigurasi(self, c, konf, jenis_data="interaktif"):
        nilai = (konf["konf"], konf["teknik"], konf["metode"], konf["N"], konf["theta"], jenis_data)
        c.execute("INSERT OR IGNORE INTO konfigurasi_pengujian (konfigurasi_fitur, teknik, metode_revise, "
                  "n_pembanding, threshold, jenis_data) VALUES (?,?,?,?,?,?)", nilai)
        return c.execute("SELECT id_konfigurasi FROM konfigurasi_pengujian WHERE konfigurasi_fitur=? AND teknik=? "
                         "AND metode_revise=? AND n_pembanding=? AND threshold=? AND jenis_data=?", nilai).fetchone()[0]

    def catat_hasil(self, nama, h, id_basis, jenis_data="interaktif"):
        with self.kunci, self._koneksi() as c:
            idk = self.id_konfigurasi(c, h["konfigurasi"], jenis_data)
            kelas_idx = int(h["per_kelas"]["kelas"].argmax())
            status = "Dikenali" if h["kelas"] != TIDAK_DIKETAHUI else "Di Bawah Threshold"
            cur = c.execute("INSERT INTO hasil_klasifikasi (id_konfigurasi, nama_berkas, kelas_prediksi, skor_dtw, "
                            "skor_konvolusi, skor_akhir, status, waktu_proses, dibuat) VALUES (?,?,?,?,?,?,?,?,?)",
                            (idk, nama, h["kelas"], float(h["per_kelas"]["dtw"][kelas_idx]),
                             float(h["per_kelas"]["konvolusi"][kelas_idx]), h["skor"], status,
                             h.get("waktu", 0.0), self._waktu()))
            id_hasil = cur.lastrowid
            urut = skor_peringkat(h["s_dtw"], h["s_konv"], h["konfigurasi"]).argsort(kind="stable")[::-1]
            c.executemany("INSERT INTO detail_retrieve (id_hasil, id_kasus, peringkat, skor_dtw, skor_konvolusi) "
                          "VALUES (?,?,?,?,?)", [(id_hasil, str(id_basis[h["idx"][j]]), r + 1, float(h["s_dtw"][j]),
                                                  float(h["s_konv"][j])) for r, j in enumerate(urut)])
            return id_hasil

    def catat_kasus(self, id_kasus, nama, jenis, label, sumber="", status="terkonfirmasi"):
        with self.kunci, self._koneksi() as c:
            c.execute("INSERT INTO kasus_audio VALUES (?,?,?,?,?,?,?)",
                      (id_kasus, nama, jenis, label, sumber, status, self._waktu()))

    def riwayat(self, batas=50):
        with self._koneksi() as c:
            return c.execute("SELECT h.id_hasil, h.nama_berkas, k.konfigurasi_fitur, h.kelas_prediksi, h.skor_akhir, "
                             "h.status, h.waktu_proses, h.dibuat FROM hasil_klasifikasi h JOIN konfigurasi_pengujian k "
                             "USING(id_konfigurasi) ORDER BY h.id_hasil DESC LIMIT ?", (batas,)).fetchall()

    def simpan_evaluasi(self, konf, jenis_data, baris):
        with self.kunci, self._koneksi() as c:
            idk = self.id_konfigurasi(c, konf, jenis_data)
            c.execute("DELETE FROM evaluasi_kinerja WHERE id_konfigurasi=?", (idk,))
            c.executemany("INSERT INTO evaluasi_kinerja (id_konfigurasi, kelas, akurasi, presisi, recall, dibuat) "
                          "VALUES (?,?,?,?,?,?)", [(idk, k, a, p, r, self._waktu()) for k, a, p, r in baris])


# ---------------------------------------------------------------------------
# 8. Sistem terpadu: klasifikasi, retain, hak akses (F7, F9)
# ---------------------------------------------------------------------------
POLA_ID = re.compile(r"^(basis|retain)_[0-9a-z_\-]{1,80}$")
HAK_AKSES = {"Pengguna": {"klasifikasi", "riwayat"},
             "Peneliti": {"klasifikasi", "riwayat", "retain", "evaluasi", "bangun_basis"}}


def boleh_evaluasi(peran):
    return "evaluasi" in HAK_AKSES.get(peran, set())


class Sistem:
    """Memuat model, mengklasifikasi kasus baru, menyimpan kasus (retain), dan mencatat ke basis data."""

    def __init__(self, root=None):
        self.model = Path(root) / "data" / "model" if root else MODEL
        z = np.load(self.model / "normalisasi.npz")
        self.stat = {"mfcc": (z["mfcc_rata"], z["mfcc_sb"]), "sc": (z["sc_rata"], z["sc_sb"])}
        self.templat, self.basis, self.stat_vektor = {}, {}, {}
        for konf in KONFIGURASI:
            if not ada_npz(self.model / f"basis_{konf}.npz"):   # konfigurasi yang belum dibangun dilewati
                continue
            t = np.load(self.model / f"templat_{konf}.npz")
            self.templat[konf] = [{"barycenter": t["barycenter"][k], "posisi": [int(p) for p in t["posisi"][k]]}
                                  for k in range(len(KELAS))]
            b = muat_npz(self.model / f"basis_{konf}.npz")
            self.basis[konf] = {"segmen": b["segmen"], "vektor": b["vektor"], "label": b["label"],
                                "nama": b["nama"], "id": np.array([f"basis_{n}" for n in b["nama"]])}
            if "vektor_rata" in b.files:
                self.stat_vektor[konf] = (b["vektor_rata"], b["vektor_sb"])
        self.folder_retain = self.model / "retain"
        self.db = BasisData(self.model / "cbr.sqlite")
        self.retain_aktif = True
        self._kunci = threading.Lock()   # Sistem dipakai bersama oleh semua sesi aplikasi
        self._muat_retain()

    # ---------- representasi ----------
    def urutan(self, mfcc_mentah, sc_mentah, konf):
        norm = {"mfcc": normalisasi(mfcc_mentah, self.stat["mfcc"]),
                "sc": normalisasi(sc_mentah, self.stat["sc"])}
        return susun_konfigurasi(norm, konf).astype(np.float32)

    def fitur_berkas(self, isi: bytes, nama: str):
        x = praproses(isi, nama)
        f = ekstrak(x)
        return f["mfcc"].astype(np.float32), f["sc"].astype(np.float32)

    # ---------- klasifikasi ----------
    def klasifikasi_urutan(self, U, konf, teknik="gabungan", metode="overall", theta=0.70, N=48, kecuali=None):
        if konf not in self.basis:
            raise ValueError(f"Basis kasus konfigurasi '{konf}' belum dibangun. Jalankan notebook 02.")
        vq = vektor_kasus(U, konf, self.stat_vektor.get(konf))
        idx, label, s_dtw, s_konv = retrieve(U, vq, self.basis[konf], self.templat[konf], N, kecuali,
                                             optimal=optimal(konf))
        kelas, skor, per_kelas = revise(label, s_dtw, s_konv, teknik, metode, theta)
        return {"kelas": kelas, "skor": skor, "per_kelas": per_kelas, "idx": idx, "label": label,
                "s_dtw": s_dtw, "s_konv": s_konv}

    def klasifikasi_berkas(self, isi, nama, konf="gabungan", teknik="gabungan", metode="overall",
                           theta=0.70, N=48, catat=True):
        t0 = time.perf_counter()
        mfcc_, sc_ = self.fitur_berkas(isi, nama)
        U = self.urutan(mfcc_, sc_, konf)
        h = self.klasifikasi_urutan(U, konf, teknik, metode, theta, N)
        h["waktu"] = time.perf_counter() - t0
        h["mfcc"], h["sc"] = mfcc_, sc_
        h["konfigurasi"] = dict(konf=konf, teknik=teknik, metode=metode, theta=theta, N=N)
        if catat:
            h["id_hasil"] = self.db.catat_hasil(nama, h, self.basis[konf]["id"])
        return h

    # ---------- retain ----------
    def _muat_retain(self):
        folder = self.folder_retain
        if not folder.exists():
            return
        for berkas in sorted(folder.glob("*.npz")):
            z = np.load(berkas, allow_pickle=False)
            for konf in self.basis:
                if f"segmen_{konf}" in z.files:          # kasus retain lama tidak memiliki konfigurasi optimal
                    self._tambah(konf, z[f"segmen_{konf}"], z[f"vektor_{konf}"], int(z["label"]), str(z["id"]),
                                 str(z["nama"]))

    def _tambah(self, konf, segmen, vektor, label, id_kasus, nama):
        # Larik baru disusun lengkap lalu diganti sekaligus, sehingga klasifikasi yang
        # berjalan bersamaan selalu melihat segmen, vektor, dan label yang sepanjang.
        b = self.basis[konf]
        self.basis[konf] = {"segmen": np.concatenate([b["segmen"], segmen[None]]),
                            "vektor": np.concatenate([b["vektor"], vektor[None]]),
                            "label": np.concatenate([b["label"], [label]]),
                            "nama": np.concatenate([b["nama"], [nama]]),
                            "id": np.concatenate([b["id"], [id_kasus]])}

    def retain(self, mfcc_, sc_, label_terkonfirmasi, nama, peran="Peneliti", status_hasil=None):
        """Retain (F7): hanya oleh Peneliti, label dikonfirmasi, bukan 'Tidak Diketahui'."""
        if peran != "Peneliti":
            raise PermissionError("Retain hanya dapat dilakukan oleh Peneliti.")
        if not self.retain_aktif:
            raise PermissionError("Retain dinonaktifkan selama evaluasi kinerja.")
        if status_hasil == TIDAK_DIKETAHUI or label_terkonfirmasi not in KELAS:
            raise ValueError("Kasus berstatus 'Tidak Diketahui' tidak disimpan.")
        t0 = time.perf_counter()
        k = KELAS.index(label_terkonfirmasi)
        id_kasus = f"retain_{uuid.uuid4().hex[:12]}"
        assert POLA_ID.match(id_kasus)
        isi = {"id": id_kasus, "nama": Path(nama).name, "label": k}
        for konf in self.basis:
            U = self.urutan(mfcc_, sc_, konf)
            isi[f"segmen_{konf}"] = segmen_terhadap_templat(U[None], self.templat[konf][k], konf)[0]
            isi[f"vektor_{konf}"] = vektor_kasus(U, konf, self.stat_vektor.get(konf))
        with self._kunci:
            folder = self.folder_retain; folder.mkdir(exist_ok=True)
            with open(folder / f"{id_kasus}.npz", "xb") as f:          # mode eksklusif: tidak menimpa
                np.savez(f, **isi)
            for konf in self.basis:
                self._tambah(konf, isi[f"segmen_{konf}"], isi[f"vektor_{konf}"], k, id_kasus, isi["nama"])
            self.db.catat_kasus(id_kasus, isi["nama"], "retain", label_terkonfirmasi)
        return id_kasus, time.perf_counter() - t0

    def jumlah_kasus(self, konf="gabungan"):
        return len(self.basis[konf]["label"])


# ---------------------------------------------------------------------------
# 9. Metrik evaluasi (subbab 2.6 dan 3.4.2)
# ---------------------------------------------------------------------------
BARIS = KELAS + ["Di Luar Kelas"]
KOLOM = KELAS + [TIDAK_DIKETAHUI]
N_MAKS = 96


def subset_n(N, n_maks=N_MAKS):
    """Indeks kasus pembanding untuk N kecil: N/6 teratas dari tiap blok kelas (bersarang)."""
    per = n_maks // len(KELAS)
    return np.concatenate([np.arange(c * per, c * per + N // len(KELAS)) for c in range(len(KELAS))])


def prediksi(r, teknik, metode, theta, N):
    sub = subset_n(N)
    hasil = []
    for q in range(len(r["nama"])):
        kelas, skor, _ = revise(r["label"][q][sub], r["s_dtw"][q][sub], r["s_konv"][q][sub], teknik, metode, theta)
        hasil.append(kelas)
    return np.array(hasil)


def matriks_konfusi(aktual, pred):
    M = np.zeros((len(BARIS), len(KOLOM)), dtype=int)
    for a, p in zip(aktual, pred):
        i = KELAS.index(a) if a in KELAS else len(KELAS)
        j = KOLOM.index(p)
        M[i, j] += 1
    return M


def metrik(aktual, pred, sumber=None):
    M = matriks_konfusi(aktual, pred)
    Kk = len(KELAS)
    dalam = M[:Kk]                         # baris enam kelas
    m_dalam = dalam.sum()
    akurasi = np.trace(dalam[:, :Kk]) / m_dalam
    presisi = np.array([M[c, c] / M[:, c].sum() if M[:, c].sum() else 0.0 for c in range(Kk)])
    recall = np.array([M[c, c] / M[c].sum() for c in range(Kk)])
    luar = M[Kk]
    hasil = {
        "akurasi": float(akurasi),
        "presisi": presisi.tolist(), "recall": recall.tolist(),
        "presisi_makro": float(presisi.mean()), "recall_makro": float(recall.mean()),
        "recall_penolakan": float(luar[Kk] / luar.sum()) if luar.sum() else None,
        "presisi_penolakan": float(luar[Kk] / M[:, Kk].sum()) if M[:, Kk].sum() else None,
        "tingkat_penolakan_keliru": float(dalam[:, Kk].sum() / m_dalam),
        "jumlah_tidak_diketahui": int(M[:, Kk].sum()),
        "akurasi_tujuh": float((np.trace(dalam[:, :Kk]) + luar[Kk]) / M.sum()),
        "matriks": M.tolist(),
    }
    if sumber is not None:
        hasil["akurasi_per_sumber"] = {}
        for s in SUMBER:
            pilih_ = np.array([(a in KELAS) and (sm == s) for a, sm in zip(aktual, sumber)])
            if pilih_.any():
                hasil["akurasi_per_sumber"][s] = float((np.array(aktual)[pilih_] == np.array(pred)[pilih_]).mean())
    return hasil


def muat_retrieve(nama):
    z = np.load(MODEL / "retrieve" / f"{nama}.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# 10a. Persiapan data (subbab 3.1, notebook 01)
# ---------------------------------------------------------------------------
def _unduh(url, tujuan):
    if tujuan.exists():
        return
    tmp = tujuan.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers["Content-Length"]); n = 0
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b); n += len(b)
            if n % (1 << 28) < (1 << 22):
                log(f"{tujuan.name}: {n/1e9:.2f}/{total/1e9:.2f} GB")
    tmp.rename(tujuan)


def _metadata_dari_arsip(arsip):
    with tarfile.open(arsip, "r:gz") as t:
        for m in t:
            if m.name.endswith("examples.json"):
                return json.load(t.extractfile(m))
    raise RuntimeError("examples.json tidak ditemukan")


def pilih_sampel(meta):
    """Pemilihan 1.000 sampel per kelas (sepertiga per sumber bunyi) dan 50 sampel per keluarga penolakan."""
    rng = random.Random(SEED)
    pilihan = []
    ringkas = {}
    for k in KELAS:
        grup = {s: sorted(n for n, (p, e) in meta.items()
                          if e["instrument_family_str"] == k and e["instrument_source_str"] == s)
                for s in SUMBER}
        target = {"acoustic": 334, "electronic": 333, "synthetic": 333}
        kurang = [s for s in SUMBER if len(grup[s]) < target[s]]
        for s in kurang:
            defisit = target[s] - len(grup[s]); target[s] = len(grup[s])
            lain = [x for x in SUMBER if x not in kurang]
            for i, x in enumerate(lain):
                target[x] += defisit // len(lain) + (1 if i >= len(lain) - defisit % len(lain) else 0)
        assert sum(target.values()) == PER_KELAS, (k, target)
        ringkas[k] = {s: (target[s], len(grup[s])) for s in SUMBER}
        for s in SUMBER:
            for n in rng.sample(grup[s], target[s]):
                pilihan.append([n, meta[n][0], k, s])
    for k in PENOLAKAN:
        semua = sorted(n for n, (p, e) in meta.items() if e["instrument_family_str"] == k)
        for n in rng.sample(semua, PER_PENOLAKAN):
            pilihan.append([n, meta[n][0], k, meta[n][1]["instrument_source_str"]])
        ringkas[k] = len(semua)
    return pilihan, ringkas


def bagi_data(pilihan):
    """Pembagian 8:2 terstratifikasi kelas dan sumber bunyi, tepat 800/200 per kelas."""
    rng = random.Random(SEED + 1)
    peran = {}
    for k in KELAS:
        grup = {s: [p[0] for p in pilihan if p[2] == k and p[3] == s] for s in SUMBER}
        kuota = {s: len(grup[s]) * 0.2 for s in SUMBER}
        uji = {s: int(kuota[s]) for s in SUMBER}
        sisa = 200 - sum(uji.values())
        for s in sorted(SUMBER, key=lambda s: -(kuota[s] - int(kuota[s])))[:sisa]:
            uji[s] += 1
        for s in SUMBER:
            g = sorted(grup[s]); rng.shuffle(g)
            for i, n in enumerate(g):
                peran[n] = "uji" if i < uji[s] else "basis"
    for k in PENOLAKAN:
        g = sorted(p[0] for p in pilihan if p[2] == k); rng.shuffle(g)
        for i, n in enumerate(g):
            peran[n] = "penolakan_validasi" if i < PER_PENOLAKAN // 2 else "penolakan_uji"
    for k in KELAS:
        basis = sorted(p[0] for p in pilihan if p[2] == k and peran[p[0]] == "basis")
        rng.shuffle(basis)
        for n in basis[:80]:
            peran[n] = "basis_validasi"
    return peran


def folder_nsynth(part):
    """Folder partisi NSynth lokal (berisi examples.json dan audio/), atau None bila tidak ada."""
    d = NSYNTH / f"nsynth-{part}"
    return d if (d / "examples.json").is_file() and (d / "audio").is_dir() else None


def muat_metadata(part):
    lokal = folder_nsynth(part)
    if lokal:
        log("metadata", part, "dari", lokal)
        with open(lokal / "examples.json", encoding="utf-8") as f:
            return json.load(f)
    if part == "train" and os.environ.get("NSYNTH_TRAIN_JSON"):
        log("metadata train dari", os.environ["NSYNTH_TRAIN_JSON"])
        with open(os.environ["NSYNTH_TRAIN_JSON"], encoding="utf-8") as f:
            return json.load(f)
    arsip = RAW / f"nsynth-{part}.jsonwav.tar.gz"
    if part != "train":
        log("unduh", part); _unduh(URL_NSYNTH.format(part), arsip)
        return _metadata_dari_arsip(arsip)
    # Arsip train 23,8 GB hanya distream sekali (saat ekstraksi berkas terpilih), sehingga
    # metadatanya harus tersedia lebih dulu dari folder lokal atau NSYNTH_TRAIN_JSON.
    raise SystemExit(
        f"Metadata partisi train tidak ditemukan. Ekstrak nsynth-train ke {NSYNTH / 'nsynth-train'} "
        "(berisi examples.json dan audio/), atau atur NSYNTH_TRAIN_JSON ke berkas examples.json partisi train.")


def siapkan_data():
    """Membaca metadata ketiga partisi, memilih dan membagi sampel, menulis manifest, lalu menyalin audio.

    Sumber: dataset lokal di NSYNTH_DIR (bawaan data/nsynth-train.jsonwav), atau unduhan Magenta
    bila folder partisi tidak ada. Mengembalikan (manifest, ketersediaan).
    """
    RAW.mkdir(parents=True, exist_ok=True); AUDIO.mkdir(parents=True, exist_ok=True)
    meta = {}
    for part in ["valid", "test", "train"]:          # urutan tetap agar hasil pemilihan identik
        for n, e in muat_metadata(part).items():
            meta[n] = (part, e)
    log("total metadata", len(meta))
    pilihan, ringkas = pilih_sampel(meta)
    peran = bagi_data(pilihan)
    with open(DATA / "ketersediaan.json", "w") as f:
        json.dump(ringkas, f, indent=1)
    with open(DATA / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["nama", "partisi", "keluarga", "sumber", "peran", "pitch", "velocity"])
        for n, p, k, s in sorted(pilihan, key=lambda x: (x[2], x[3], x[0])):
            e = meta[n][1]
            w.writerow([n, p, k, s, peran[n], e["pitch"], e["velocity"]])
    perlu = {p: {x[0] for x in pilihan if x[1] == p} for p in ["train", "valid", "test"]}
    log("perlu", {p: len(v) for p, v in perlu.items()})
    for part in ["valid", "test", "train"]:
        sisa = {n for n in perlu[part] if not (AUDIO / f"{n}.wav").exists()}
        if not sisa:
            continue
        lokal = folder_nsynth(part)
        if lokal:
            log("salin", part, len(sisa), "berkas dari", lokal)
            for nama in sorted(sisa):
                asal = lokal / "audio" / f"{nama}.wav"
                if asal.is_file():
                    sementara = AUDIO / f"{nama}.part"
                    shutil.copyfile(asal, sementara)
                    os.replace(sementara, AUDIO / f"{nama}.wav")
                    sisa.discard(nama)
            if not sisa:
                continue
            log(part, len(sisa), "berkas tidak ada di folder lokal, diambil dari arsip")
        sumber = RAW / f"nsynth-{part}.jsonwav.tar.gz"
        log("ekstrak", part, len(sisa), "berkas")
        f = open(sumber, "rb") if sumber.exists() else urllib.request.urlopen(URL_NSYNTH.format(part))
        with tarfile.open(fileobj=f, mode="r|gz") as t:
            for m in t:
                nama = Path(m.name).stem
                if m.isfile() and nama in sisa:
                    (AUDIO / f"{nama}.wav").write_bytes(t.extractfile(m).read())
                    sisa.discard(nama)
                    if len(sisa) % 250 == 0:
                        log(part, "sisa", len(sisa))
                    if not sisa:
                        break
        f.close()
    hilang = [x[0] for x in pilihan if not (AUDIO / f"{x[0]}.wav").exists()]
    log("selesai, berkas hilang:", len(hilang))
    if RAW.exists() and not any(RAW.iterdir()):
        RAW.rmdir()
    return baca_manifest(), ringkas


# ---------------------------------------------------------------------------
# 10b. Pembangunan basis kasus (UC7, notebook 02)
# ---------------------------------------------------------------------------
def _tugas_templat(arg):
    konf, k, sampel = arg
    t0 = time.time()
    if optimal(konf):          # posisi tetap, segmen dipotong tanpa penyelarasan
        tpl = bangun_templat_optimal(sampel)
        seg = np.stack([potong_tetap(u, tpl["posisi"]) for u in sampel])
        return konf, k, tpl, seg, time.time() - t0
    tpl, jalur_semua = bangun_templat(sampel, seed=SEED)
    seg = np.stack([potong_segmen(u, jl, tpl["posisi"]) for u, jl in zip(sampel, jalur_semua)])
    return konf, k, tpl, seg, time.time() - t0


def bangun_basis_kasus(n_proses=None):
    """Ekstraksi fitur, normalisasi, 24 templat kelas (6 kelas x 4 konfigurasi), dan basis kasus."""
    MODEL.mkdir(parents=True, exist_ok=True)
    man = baca_manifest()
    nama = [m["nama"] for m in man]
    fpath = MODEL / "fitur_mentah.npz"
    if fpath.exists():
        z = np.load(fpath); mfcc_, sc_ = z["mfcc"], z["sc"]
    else:
        t0 = time.time()
        mfcc_, sc_ = ekstrak_semua(nama)
        log(f"ekstraksi {len(nama)} berkas: {time.time() - t0:.1f} s")
        np.savez(fpath, mfcc=mfcc_, sc=sc_, nama=np.array(nama))
    # Penjumlahan float32 (statistik, vektor ringkas) bergantung pada susunan memori. MFCC hasil
    # ekstraksi langsung tersusun per frame (mfcc() mengembalikan transpos), sedangkan MFCC yang dimuat
    # dari fitur_mentah.npz tersusun per koefisien. Susunannya disamakan dengan ekstraksi langsung agar
    # basis kasus identik pada kedua jalur dan identik dengan yang dipakai pada Bab IV.
    mfcc_ = np.ascontiguousarray(mfcc_.transpose(0, 2, 1)).transpose(0, 2, 1)
    sc_ = np.ascontiguousarray(sc_)
    basis = np.array([m["peran"] in ("basis", "basis_validasi") for m in man])
    stat = statistik_normalisasi(mfcc_[basis], sc_[basis])
    np.savez(MODEL / "normalisasi.npz", mfcc_rata=stat["mfcc"][0], mfcc_sb=stat["mfcc"][1],
             sc_rata=stat["sc"][0], sc_sb=stat["sc"][1])
    norm = {"mfcc": normalisasi(mfcc_, stat["mfcc"]), "sc": normalisasi(sc_, stat["sc"])}
    label = np.array([KELAS.index(m["keluarga"]) if m["keluarga"] in KELAS else -1 for m in man])
    tugas, urutan_semua = [], {}
    for konf in KONFIGURASI:
        U = np.stack([susun_konfigurasi({"mfcc": norm["mfcc"][i], "sc": norm["sc"][i]}, konf)
                      for i in range(len(man))]).astype(np.float32)
        urutan_semua[konf] = U
        for k in range(len(KELAS)):
            idx = np.where(basis & (label == k))[0]
            tugas.append((konf, k, U[idx]))
    log("membangun", len(tugas), "templat kelas")
    hasil = {}
    with ProcessPoolExecutor(min(len(tugas), n_proses or jumlah_proses(15))) as ex:
        for konf, k, tpl, seg, dt in ex.map(_tugas_templat, tugas):
            hasil[(konf, k)] = (tpl, seg)
            log(f"templat {konf}/{KELAS[k]}: posisi {tpl['posisi']}, {tpl['iterasi']} iterasi DBA, {dt:.0f} s")
    ringkas = {}
    for konf in KONFIGURASI:
        U = urutan_semua[konf]
        idx_basis = np.where(basis)[0]
        segmen = np.zeros((len(idx_basis), K, L, U.shape[2]), np.float32)
        posisi_basis = {i: p for p, i in enumerate(idx_basis)}
        for k in range(len(KELAS)):
            idx = np.where(basis & (label == k))[0]
            for p, i in enumerate(idx):
                segmen[posisi_basis[i]] = hasil[(konf, k)][1][p]
        tambahan = {}
        if optimal(konf):
            mentah = np.stack([vektor_kaya_mentah(U[i]) for i in idx_basis])
            stat_v = (mentah.mean(0), np.sqrt(((mentah - mentah.mean(0)) ** 2).mean(0)) + 1e-9)
            vektor = np.stack([vektor_kaya(U[i], stat_v) for i in idx_basis])
            tambahan = {"vektor_rata": stat_v[0], "vektor_sb": stat_v[1]}
        else:
            vektor = np.stack([vektor_ringkas(U[i]) for i in idx_basis])
        simpan_npz(MODEL / f"basis_{konf}.npz", segmen=segmen, vektor=vektor, label=label[idx_basis],
                 nama=np.array([nama[i] for i in idx_basis]),
                 sumber=np.array([man[i]["sumber"] for i in idx_basis]), **tambahan)
        tp = [hasil[(konf, k)][0] for k in range(len(KELAS))]
        np.savez(MODEL / f"templat_{konf}.npz", barycenter=np.stack([t["barycenter"] for t in tp]),
                 posisi=np.array([t["posisi"] for t in tp]), varians_segmen=np.array([t["varians_segmen"] for t in tp]),
                 v=np.stack([t["v"] for t in tp]), iterasi=np.array([t["iterasi"] for t in tp]))
        ringkas[konf] = {KELAS[k]: {"posisi": tp[k]["posisi"], "iterasi": tp[k]["iterasi"],
                                    "varians_segmen": [round(x, 4) for x in tp[k]["varians_segmen"]]}
                         for k in range(len(KELAS))}
        log(f"basis {konf}: {len(idx_basis)} kasus, segmen {segmen.shape}, vektor {vektor.shape}")
    with open(MODEL / "ringkasan_templat.json", "w") as f:
        json.dump(ringkas, f, indent=1)
    return ringkas


def isi_basisdata():
    """Mengisi tabel kasus_audio, templat_kelas, dan fitur_kasus dari hasil pembangunan basis kasus."""
    db = BasisData(MODEL / "cbr.sqlite")
    man = {m["nama"]: m for m in baca_manifest()}
    waktu = time.strftime("%Y-%m-%d %H:%M:%S")
    jumlah = {}
    with sqlite3.connect(db.path) as c:
        c.execute("DELETE FROM fitur_kasus"); c.execute("DELETE FROM templat_kelas")
        c.execute("DELETE FROM kasus_audio WHERE jenis_kasus='basis'")
        b = muat_npz(MODEL / "basis_gabungan.npz")
        c.executemany("INSERT INTO kasus_audio VALUES (?,?,?,?,?,?,?)",
                      [(f"basis_{n}", f"{n}.wav", "basis", KELAS[int(l)], man[str(n)]["sumber"], "terkonfirmasi", waktu)
                       for n, l in zip(b["nama"], b["label"])])
        for konf in KONFIGURASI:
            if not (MODEL / f"templat_{konf}.npz").exists():
                continue
            t = np.load(MODEL / f"templat_{konf}.npz")
            id_t = {}
            for k in range(len(KELAS)):
                cur = c.execute("INSERT INTO templat_kelas (kelas, konfigurasi, posisi_segmen, panjang_segmen, varians_segmen, "
                                "iterasi_dba) VALUES (?,?,?,?,?,?)", (KELAS[k], konf, json.dumps([int(p) for p in t["posisi"][k]]),
                                                                       L, json.dumps([round(float(v), 4) for v in t["varians_segmen"][k]]),
                                                                       int(t["iterasi"][k])))
                id_t[k] = cur.lastrowid
            bk = muat_npz(MODEL / f"basis_{konf}.npz")
            dim = int(bk["segmen"].shape[-1])
            c.executemany("INSERT INTO fitur_kasus (id_kasus, konfigurasi, id_templat, dimensi, berkas_npz) VALUES (?,?,?,?,?)",
                          [(f"basis_{n}", konf, id_t[int(l)], dim, f"basis_{konf}.npz#{i}")
                           for i, (n, l) in enumerate(zip(bk["nama"], bk["label"]))])
        for tabel in ["kasus_audio", "templat_kelas", "fitur_kasus", "konfigurasi_pengujian", "hasil_klasifikasi",
                      "detail_retrieve", "evaluasi_kinerja"]:
            jumlah[tabel] = c.execute(f"SELECT COUNT(*) FROM {tabel}").fetchone()[0]
    return jumlah


# ---------------------------------------------------------------------------
# 10c. Retrieve massal dan skenario pengujian (subbab 3.4.2, notebook 04)
# ---------------------------------------------------------------------------
_S = None


def _init_pekerja():
    global _S
    _S = Sistem(ROOT)
    _S.retain_aktif = False


def _retrieve_satu(arg):
    mfcc_, sc_, konf, kecuali = arg
    U = _S.urutan(mfcc_, sc_, konf)
    t0 = time.perf_counter()
    h = _S.klasifikasi_urutan(U, konf, N=N_MAKS, kecuali=kecuali)
    return h["label"], h["s_dtw"].astype(np.float32), h["s_konv"].astype(np.float32), time.perf_counter() - t0


def retrieve_massal(n_proses=None, ulang=False):
    """Skor retrieve (N = 96) untuk data validasi dan data uji pada keempat konfigurasi fitur.

    Skor disimpan agar seluruh skenario (teknik, metode revise, threshold, dan N bersarang)
    dapat dihitung tanpa mengulang retrieve. Retain dinonaktifkan; kasus validasi dikeluarkan
    dari pembandingnya sendiri (leave-one-out).
    """
    man = baca_manifest()
    z = np.load(MODEL / "fitur_mentah.npz")
    mfcc_, sc_ = z["mfcc"], z["sc"]
    nama_basis = list(muat_npz(MODEL / "basis_gabungan.npz")["nama"])
    posisi_basis = {n: i for i, n in enumerate(nama_basis)}
    set_data = {
        "validasi": [i for i, m in enumerate(man) if m["peran"] in ("basis_validasi", "penolakan_validasi")],
        "uji": [i for i, m in enumerate(man) if m["peran"] in ("uji", "penolakan_uji")],
    }
    out = MODEL / "retrieve"; out.mkdir(exist_ok=True)
    rencana = [(j, k) for k in KONFIGURASI for j in ("validasi", "uji")]
    with ProcessPoolExecutor(n_proses or jumlah_proses(), initializer=_init_pekerja) as ex:
        for nama_set, konf in rencana:
            tujuan = out / f"{nama_set}_{konf}.npz"
            if tujuan.exists() and not ulang:
                continue
            idx = set_data[nama_set]
            arg = [(mfcc_[i], sc_[i], konf, posisi_basis.get(man[i]["nama"]) if man[i]["peran"] == "basis_validasi" else None)
                   for i in idx]
            t0 = time.time()
            hasil = list(ex.map(_retrieve_satu, arg, chunksize=4))
            np.savez(tujuan, nama=np.array([man[i]["nama"] for i in idx]),
                     keluarga=np.array([man[i]["keluarga"] for i in idx]),
                     sumber=np.array([man[i]["sumber"] for i in idx]),
                     label=np.stack([h[0] for h in hasil]), s_dtw=np.stack([h[1] for h in hasil]),
                     s_konv=np.stack([h[2] for h in hasil]), waktu=np.array([h[3] for h in hasil]))
            log(f"{nama_set}/{konf}: {len(idx)} kueri, {time.time() - t0:.0f} s")


def jalankan_skenario(r, teknik, metode, theta, N):
    pred = prediksi(r, teknik, metode, theta, N)
    m = metrik(list(r["keluarga"]), list(pred), list(r["sumber"]))
    m.update(teknik=teknik, metode=metode, theta=theta, N=N, waktu_retrieve_rata=float(r["waktu"].mean()))
    bebas = prediksi(r, teknik, metode, -1.0, N)          # tanpa threshold: kelas skor tertinggi
    dalam = np.array([k in KELAS for k in r["keluarga"]])
    m["akurasi_tanpa_threshold"] = float((bebas[dalam] == r["keluarga"][dalam]).mean())
    m["sebaran_skor"] = {
        "dtw_maks_rata": float(np.mean([r["s_dtw"][q][subset_n(N)].max() for q in range(len(r["nama"]))])),
        "konv_maks_rata": float(np.mean([r["s_konv"][q][subset_n(N)].max() for q in range(len(r["nama"]))]))}
    return m


THETA_KISI = [round(x, 2) for x in np.arange(0.50, 0.96, 0.01)]


def evaluasi_optimal():
    """Konfigurasi optimal (10 MFCC + SC, segmen tetap, DTW per dimensi, revise rata-rata).

    Threshold dipilih pada data validasi dengan kriteria akurasi tujuh kelas seperti laporan,
    lalu data uji dievaluasi satu kali dengan pengaturan terpilih.
    """
    if not (MODEL / "retrieve" / "validasi_optimal.npz").exists():
        return None
    N = 48
    val, uji = muat_retrieve("validasi_optimal"), muat_retrieve("uji_optimal")
    perbandingan = {f"{t}_{m}": jalankan_skenario(val, t, m, -1.0, N)["akurasi"]
                    for t, m in [("dtw", "overall"), ("konvolusi", "overall"), ("gabungan", "rata"),
                                 ("gabungan", "highest"), ("gabungan", "overall")]}
    kalibrasi = {f"{th:.2f}": jalankan_skenario(val, "gabungan", "rata", th, N) for th in THETA_KISI}
    theta = float(max(kalibrasi, key=lambda k: (round(kalibrasi[k]["akurasi_tujuh"], 6), -float(k))))
    pilih_ = dict(konfigurasi="optimal", teknik="gabungan", metode="rata", theta=theta, N=N)
    return {"terpilih": pilih_, "akurasi_tanpa_threshold_validasi": perbandingan,
            "kalibrasi": {k: {x: v[x] for x in ("akurasi", "akurasi_tujuh", "recall_penolakan", "tingkat_penolakan_keliru")}
                          for k, v in kalibrasi.items()},
            "validasi": jalankan_skenario(val, "gabungan", "rata", theta, N),
            "uji": jalankan_skenario(uji, "gabungan", "rata", theta, N)}


def skenario():
    """Skenario 1 sampai 4 (subbab 3.4.2) pada konfigurasi laporan, ditambah evaluasi konfigurasi optimal."""
    hasil = {}
    val = muat_retrieve("validasi_gabungan")
    s1 = {t: jalankan_skenario(val, t, "overall", 0.70, 48) for t in ["dtw", "konvolusi", "gabungan"]}
    hasil["skenario1"] = s1
    s2 = {f"{m}_{th:.2f}": jalankan_skenario(val, "gabungan", m, th, 48) for m in ["highest", "overall"] for th in [0.60, 0.70, 0.80]}
    hasil["skenario2"] = s2
    terbaik_teknik = max(s1, key=lambda t: s1[t]["akurasi"])
    if terbaik_teknik == "gabungan":
        kunci = max(s2, key=lambda k: s2[k]["akurasi_tujuh"])
        metode, theta = kunci.split("_")[0], float(kunci.split("_")[1])
    else:
        metode = "overall"
        kandidat = {th: jalankan_skenario(val, terbaik_teknik, metode, th, 48) for th in [0.60, 0.70, 0.80]}
        hasil["skenario2_teknik_tunggal"] = {f"{th:.2f}": v for th, v in kandidat.items()}
        theta = max(kandidat, key=lambda th: kandidat[th]["akurasi_tujuh"])
    s3 = {str(N): jalankan_skenario(val, terbaik_teknik, metode, theta, N) for N in [12, 24, 48, 96]}
    hasil["skenario3"] = s3
    N_terbaik = int(max(s3, key=lambda n: (round(s3[n]["akurasi_tujuh"], 3), -int(n))))
    hasil["terpilih"] = dict(teknik=terbaik_teknik, metode=metode, theta=theta, N=N_terbaik)
    s4 = {}
    for konf in KONFIGURASI_LAPORAN:
        s4[konf] = jalankan_skenario(muat_retrieve(f"uji_{konf}"), terbaik_teknik, metode, theta, N_terbaik)
        s4[konf]["validasi"] = jalankan_skenario(muat_retrieve(f"validasi_{konf}"), terbaik_teknik, metode, theta, N_terbaik)
    hasil["skenario4"] = s4
    hasil["optimal"] = evaluasi_optimal()
    with open(MODEL / "hasil_skenario.json", "w") as f:
        json.dump(hasil, f, indent=1)
    return hasil


def analisis():
    """Akurasi tanpa threshold per teknik dan sebaran skor maksimum (pembahasan subbab 4.2.7)."""
    with open(MODEL / "hasil_skenario.json") as f:
        pilih_ = json.load(f)["terpilih"]
    N = pilih_["N"]; sub = subset_n(N)
    hasil = {}

    def auc(pos, neg):
        pos = np.asarray(pos)[:, None]; neg = np.asarray(neg)[None, :]
        return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))

    for jenis in ["validasi", "uji"]:
        for konf in KONFIGURASI:
            if not (MODEL / "retrieve" / f"{jenis}_{konf}.npz").exists():
                continue
            r = muat_retrieve(f"{jenis}_{konf}")
            dalam = np.array([k in KELAS for k in r["keluarga"]])
            baris = {}
            for teknik, metode in [("dtw", "overall"), ("konvolusi", "overall"), ("gabungan", "overall"),
                                   ("gabungan", "highest"), ("gabungan", "rata")]:
                pred = prediksi(r, teknik, metode, -1.0, N)
                baris[f"{teknik}_{metode}"] = float((pred[dalam] == r["keluarga"][dalam]).mean())
            skor = {"dtw": [], "konvolusi": []}
            for q in range(len(r["nama"])):
                _, _, pk = revise(r["label"][q][sub], r["s_dtw"][q][sub], r["s_konv"][q][sub], "gabungan", "overall", 0.7)
                skor["dtw"].append(pk["dtw"].max()); skor["konvolusi"].append(pk["konvolusi"].max())
            sebaran = {}
            for t in skor:
                s = np.array(skor[t])
                sebaran[t] = {"dalam_rata": float(s[dalam].mean()), "dalam_sb": float(s[dalam].std()),
                              "luar_rata": float(s[~dalam].mean()), "luar_sb": float(s[~dalam].std()),
                              "dalam_p10": float(np.percentile(s[dalam], 10)), "dalam_p90": float(np.percentile(s[dalam], 90)),
                              "luar_p10": float(np.percentile(s[~dalam], 10)), "luar_p90": float(np.percentile(s[~dalam], 90)),
                              "auc_penolakan": auc(s[dalam], s[~dalam])}
            hasil[f"{jenis}_{konf}"] = {"akurasi_tanpa_threshold": baris, "sebaran_skor_maks": sebaran,
                                        "waktu_retrieve_N96": float(r["waktu"].mean())}
    with open(MODEL / "hasil_analisis.json", "w") as f:
        json.dump(hasil, f, indent=1)
    return hasil


# ---------------------------------------------------------------------------
# 10d. Pengujian non-fungsional dan black box (subbab 3.4.1, notebook 03)
# ---------------------------------------------------------------------------
def nonfungsional():
    """Verifikasi NF1, NF2, NF3, NF6 (sidik fitur), dan NF8 (Tabel 9)."""
    import platform
    man = baca_manifest()
    uji = [m for m in man if m["peran"] == "uji"]
    rng = np.random.default_rng(7)
    contoh = [uji[i] for i in rng.choice(len(uji), 30, replace=False)]
    S = Sistem(ROOT)
    tmp = Path(tempfile.mkdtemp())
    S.folder_retain = tmp / "retain"; S.db = BasisData(tmp / "uji.sqlite")
    hasil = {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__}
    isi0 = (AUDIO / f"{contoh[0]['nama']}.wav").read_bytes()
    S.klasifikasi_berkas(isi0, "pemanasan.wav", catat=False)
    nf1 = {}
    for konf in S.basis:
        for N in [12, 24, 48, 96]:
            w = []
            for m in contoh:
                isi = (AUDIO / f"{m['nama']}.wav").read_bytes()
                h = S.klasifikasi_berkas(isi, m["nama"] + ".wav", konf=konf, N=N, catat=False)
                w.append(h["waktu"])
            nf1[f"{konf}_N{N}"] = {"rata": float(np.mean(w)), "maks": float(np.max(w))}
    hasil["NF1"] = nf1
    a = S.klasifikasi_berkas(isi0, "a.wav", catat=False); b = S.klasifikasi_berkas(isi0, "a.wav", catat=False)
    hasil["NF2_identik"] = bool(a["kelas"] == b["kelas"] and np.array_equal(a["s_dtw"], b["s_dtw"])
                                and np.array_equal(a["s_konv"], b["s_konv"]))
    awal = S.jumlah_kasus()
    waktu_retain = []
    for k in KELAS:
        for m in [x for x in uji if x["keluarga"] == k][:20]:
            isi = (AUDIO / f"{m['nama']}.wav").read_bytes()
            mf, sc_ = S.fitur_berkas(isi, m["nama"] + ".wav")
            _, dt = S.retain(mf, sc_, k, m["nama"] + ".wav")
            waktu_retain.append(dt)
    hasil["NF3"] = {"kasus_awal": awal, "kasus_akhir": S.jumlah_kasus(), "retain_rata": float(np.mean(waktu_retain)),
                    "retain_maks": float(np.max(waktu_retain)),
                    "bentuk_segmen": list(S.basis["gabungan"]["segmen"].shape[1:])}
    w2 = []
    for N in [12, 24, 48, 96]:
        h = [S.klasifikasi_berkas((AUDIO / f"{m['nama']}.wav").read_bytes(), "x.wav", N=N, catat=False)["waktu"]
             for m in contoh[:10]]
        w2.append(float(np.mean(h)))
    hasil["NF3"]["waktu_setelah_retain"] = dict(zip(["12", "24", "48", "96"], w2))
    sinyal = np.random.default_rng(0).standard_normal((8, 1024))
    hasil["NF8_selisih_fft_dft"] = float(np.abs(fft_radix2(sinyal) - dft_langsung(sinyal)).max())
    t = np.arange(64000) / 16000
    x = np.sin(2 * np.pi * 440 * t) * np.exp(-2 * t) + 0.3 * np.sin(2 * np.pi * 1320 * t) * np.exp(-3 * t)
    f = ekstrak(x)
    hasil["NF6_sidik"] = {"mfcc_jumlah": float(f["mfcc"].sum()), "sc_jumlah": float(f["sc"].sum())}
    with open(MODEL / "hasil_nonfungsional.json", "w") as fh:
        json.dump(hasil, fh, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    return hasil


def _buat_wav(x, sr=16000, kanal=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(kanal); w.setsampwidth(2); w.setframerate(sr)
        y = np.clip(x, -1, 1)
        if kanal == 2:
            y = np.stack([y, y], 1).reshape(-1)
        w.writeframes((y * 32000).astype("<i2").tobytes())
    return buf.getvalue()


def _nada(durasi, sr=16000):
    t = np.arange(int(round(durasi * sr))) / sr
    return 0.8 * np.sin(2 * np.pi * 440 * t) * np.exp(-t)


def _ditolak(isi, nama):
    try:
        praproses(isi, nama); return None
    except BerkasTidakValid as e:
        return str(e)


def black_box():
    """Pengujian black box 1 sampai 22 (Tabel 8) dengan pengaturan terpilih Bab IV."""
    HASIL = []

    def catat(no, nama, lulus, keterangan):
        HASIL.append({"no": no, "skenario": nama, "lulus": bool(lulus), "keterangan": keterangan})

    man = baca_manifest()
    with open(MODEL / "hasil_skenario.json") as f:
        pilihan = json.load(f)["terpilih"]
    par = dict(teknik=pilihan["teknik"], metode=pilihan["metode"], theta=pilihan["theta"])
    S = Sistem(ROOT)
    tmp = Path(tempfile.mkdtemp())
    S.folder_retain = tmp / "retain"; S.db = BasisData(tmp / "uji.sqlite")
    uji = [m for m in man if m["peran"] == "uji"]
    berkas = lambda m: (AUDIO / f"{m['nama']}.wav").read_bytes()
    contoh = uji[0]
    h = S.klasifikasi_berkas(berkas(contoh), contoh["nama"] + ".wav", **par)
    catat(1, "Input berkas audio valid", h["kelas"] is not None, f"diterima, prediksi {h['kelas']}")
    e = _ditolak(berkas(contoh), "lagu.mp3")
    catat(2, "Format tidak didukung", e is not None and "Format" in e, e)
    e1, e2 = _ditolak(_buat_wav(_nada(3.0)), "a.wav"), _ditolak(_buat_wav(_nada(5.0)), "b.wav")
    catat(3, "Durasi di luar toleransi", e1 and e2 and "Durasi" in e1 and "Durasi" in e2, f"3,0 s: {e1}; 5,0 s: {e2}")
    ok = True; ket = []
    for konf in S.basis:
        h = S.klasifikasi_berkas(berkas(contoh), "k.wav", konf=konf, **par)
        ok &= h["konfigurasi"]["konf"] == konf; ket.append(f"{konf}: {h['kelas']}")
    catat(4, "Pemilihan konfigurasi fitur", ok, "; ".join(ket))
    ok = True; jumlah = 0
    for k in KELAS:
        for s in SUMBER:
            m = next(x for x in man if x["keluarga"] == k and x["sumber"] == s)
            mf, sc_ = S.fitur_berkas(berkas(m), "f.wav")
            U = S.urutan(mf, sc_, "gabungan")
            ok &= mf.shape == (30, 251) and sc_.shape == (7, 251) and U.shape == (251, 37)
            ok &= bool(np.isfinite(mf).all() and np.isfinite(sc_).all()); jumlah += 1
    catat(5, "Ekstraksi fitur audio bersih", ok, f"{jumlah} sampel (6 kelas x 3 sumber): 30x251, 7x251, 37x251 tanpa NaN")
    ok = set(KONFIGURASI_LAPORAN) <= set(S.templat) and all(len(S.templat[k]) == 6 for k in S.templat)
    bentuk = {k: S.basis[k]["segmen"].shape for k in S.basis}
    ok &= all(v[0] == 4800 and v[1:3] == (3, 60) for v in bentuk.values())
    catat(6, "Pembangunan basis kasus", ok,
          f"{6 * len(S.templat)} templat; segmen {', '.join(f'{k} {v}' for k, v in bentuk.items())}")
    U = S.urutan(*S.fitur_berkas(berkas(contoh), "p.wav"), "gabungan")
    idx, _ = praseleksi(vektor_ringkas(U), S.basis["gabungan"]["vektor"], S.basis["gabungan"]["label"], 48)
    per = np.bincount(S.basis["gabungan"]["label"][idx], minlength=6)
    catat(7, "Pra seleksi kasus pembanding", len(idx) == 48 and (per == 8).all(), f"{len(idx)} kasus, per kelas {per.tolist()}")
    h = S.klasifikasi_urutan(U, "gabungan", N=48, **par)
    ok = len(h["s_dtw"]) == 48 and len(h["s_konv"]) == 48
    ok &= bool(((h["s_dtw"] >= 0) & (h["s_dtw"] <= 1) & (h["s_konv"] >= 0) & (h["s_konv"] <= 1)).all())
    catat(8, "Retrieve terhadap kasus pembanding", ok,
          f"48 skor DTW ({h['s_dtw'].min():.3f} sampai {h['s_dtw'].max():.3f}), 48 skor konvolusi "
          f"({h['s_konv'].min():.3f} sampai {h['s_konv'].max():.3f})")
    a = revise(h["label"], h["s_dtw"], h["s_konv"], "dtw", "overall", par["theta"])
    b = revise(h["label"], h["s_dtw"], np.random.default_rng(0).random(48), "dtw", "overall", par["theta"])
    catat(9, "Revise satu teknik (DTW)", a[0] == b[0] and a[1] == b[1], "keputusan tidak berubah saat skor konvolusi diacak")
    kelas, skor, _ = revise(h["label"], h["s_dtw"], h["s_konv"], "gabungan", "highest", par["theta"])
    semua = np.concatenate([h["s_dtw"], h["s_konv"]]); j = int(semua.argmax())
    harap = KELAS[np.concatenate([h["label"], h["label"]])[j]] if semua.max() > par["theta"] else TIDAK_DIKETAHUI
    catat(10, "Revise highest pick", kelas == harap and abs(skor - semua.max()) < 1e-12,
          f"skor tertinggi dari 96 skor = {semua.max():.3f}, hasil {kelas}")
    lab = np.array([0, 1]); sd = np.array([0.82, 0.74]); sk = np.array([0.78, 0.85])
    k1, s1, _ = revise(lab, sd, sk, "gabungan", "overall", 0.70)
    lab2 = np.array([0, 1]); sd2 = np.array([0.65, 0.74]); sk2 = np.array([0.90, 0.85])
    k2, s2, _ = revise(lab2, sd2, sk2, "gabungan", "overall", 0.70)
    catat(11, "Revise overall pick", k1 == KELAS[0] and abs(s1 - 0.80) < 1e-9 and k2 == KELAS[0] and abs(s2 - 0.90) < 1e-9,
          f"contoh subbab 3.3.5: {k1} {s1:.3f}; satu teknik di bawah threshold: {k2} {s2:.3f}")
    tolak = [m for m in man if m["peran"] == "penolakan_uji"]
    hasil12 = [S.klasifikasi_berkas(berkas(m), "t.wav", N=pilihan["N"], catat=False, **par)["kelas"] for m in tolak]
    td = sum(k == TIDAK_DIKETAHUI for k in hasil12)
    catat(12, "Skor di bawah threshold (data penolakan)", td == len(tolak),
          f"{td} dari {len(tolak)} berkas brass, organ, string, dan synth lead ditandai Tidak Diketahui")
    mf, sc_ = S.fitur_berkas(berkas(contoh), "r.wav")
    awal = S.jumlah_kasus()
    id1, dt = S.retain(mf, sc_, contoh["keluarga"], "r.wav")
    id2, _ = S.retain(mf, sc_, contoh["keluarga"], "r.wav")
    U = S.urutan(mf, sc_, "gabungan")
    idx, _ = praseleksi(vektor_ringkas(U), S.basis["gabungan"]["vektor"], S.basis["gabungan"]["label"], 48)
    terpilih = id1 in set(S.basis["gabungan"]["id"][idx])
    catat(13, "Retain kasus baru berlabel", id1 != id2 and S.jumlah_kasus() == awal + 2 and terpilih,
          f"{id1} dan {id2} tersimpan ({dt:.3f} s), kasus {awal} -> {S.jumlah_kasus()}, terpilih pada pra seleksi: {terpilih}")
    try:
        S.retain(mf, sc_, TIDAK_DIKETAHUI, "td.wav", status_hasil=TIDAK_DIKETAHUI); ok = False
    except ValueError:
        ok = True
    catat(14, "Retain kasus Tidak Diketahui", ok, "ditolak, kasus tidak disimpan")
    try:
        S.retain(mf, sc_, contoh["keluarga"], "x.wav", peran="Pengguna"); ok = False
    except PermissionError:
        ok = True
    catat(15, "Hak akses retain dan evaluasi", ok and not boleh_evaluasi("Pengguna") and boleh_evaluasi("Peneliti"),
          "peran Pengguna tidak dapat retain maupun membuka Evaluasi Kinerja")
    S.retain_aktif = False; n0 = S.jumlah_kasus()
    try:
        S.retain(mf, sc_, contoh["keluarga"], "y.wav"); ok = False
    except PermissionError:
        ok = True
    catat(16, "Retain saat evaluasi kinerja", ok and S.jumlah_kasus() == n0, "retain nonaktif, jumlah kasus tetap")
    S.retain_aktif = True
    r = muat_retrieve("uji_gabungan")
    pred = prediksi(r, par["teknik"], par["metode"], par["theta"], pilihan["N"])
    m = metrik(list(r["keluarga"]), list(pred), list(r["sumber"]))
    kunci = ["akurasi", "presisi", "recall", "presisi_makro", "recall_makro", "matriks", "recall_penolakan",
             "tingkat_penolakan_keliru", "akurasi_per_sumber"]
    catat(17, "Permintaan hasil evaluasi kinerja", all(k in m for k in kunci) and np.array(m["matriks"]).shape == (7, 7),
          "akurasi, presisi, recall, rata-rata makro, matriks 7x7, ukuran penolakan, akurasi per sumber tersedia")
    riw = S.db.riwayat(10)
    catat(18, "Peninjauan riwayat pengujian", len(riw) >= 1 and len(riw[0]) == 8,
          f"{len(riw)} entri: berkas, konfigurasi, prediksi, skor, status, waktu")
    e = _ditolak(_buat_wav(_nada(4.0), kanal=2), "stereo.wav")
    catat(19, "Input berkas stereo", e is not None and "kanal" in e, e)
    e = _ditolak(berkas(contoh)[: 5000], "rusak.wav")
    e2 = _ditolak(b"RIFF" + b"\x00" * 100, "acak.wav")
    catat(20, "Input berkas rusak", e is not None and e2 is not None, f"terpotong: {e}; header rusak: {e2}")
    y = praproses(_buat_wav(_nada(4.0, 44100), 44100), "s44.wav")
    f = ekstrak(y)
    catat(21, "Input laju sampel 44.100 Hz", len(y) == 64000 and f["mfcc"].shape == (30, 251),
          f"dikonversi ke 16.000 Hz ({len(y)} sampel), MFCC {f['mfcc'].shape[0]} x {f['mfcc'].shape[1]}")
    status = {d: _ditolak(_buat_wav(_nada(d)), "d.wav") is None for d in [3.49, 3.50, 4.50, 4.51]}
    catat(22, "Batas toleransi durasi", status == {3.49: False, 3.50: True, 4.50: True, 4.51: False},
          ", ".join(f"{str(d).replace('.', ',')} s {'diterima' if v else 'ditolak'}" for d, v in status.items()))
    with open(MODEL / "hasil_black_box.json", "w") as fh:
        json.dump(HASIL, fh, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    return HASIL


# ---------------------------------------------------------------------------
# 10e. Grafik laporan (matplotlib, di luar proses inti)
# ---------------------------------------------------------------------------
SERI = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]        # urutan kategori tetap
_TEKS, _TEKS2, _GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _plt():
    import matplotlib
    import sys
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8a8984", "axes.labelcolor": _TEKS,
                         "xtick.color": _TEKS2, "ytick.color": _TEKS2})
    return matplotlib, plt


def _persen(x):
    return f"{x * 100:.1f}".replace(".", ",")


def _gaya_persen(matplotlib, ax, ylabel, ymax=1.0):
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(axis="y", color=_GRID, lw=0.8); ax.set_axisbelow(True)


def _batang(ax, kategori, seri, nama_seri):
    """Batang berkelompok: satu warna per seri, celah antarbatang, nilai di atas batang."""
    n = len(seri); lebar = 0.8 / n
    x = np.arange(len(kategori))
    for i, (nilai, nama) in enumerate(zip(seri, nama_seri)):
        pos = x - 0.4 + lebar * (i + 0.5)
        b = ax.bar(pos, nilai, width=lebar * 0.88, color=SERI[i], label=nama, zorder=2)
        for r, v in zip(b, nilai):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.012, _persen(v), ha="center", va="bottom", fontsize=8.5, color=_TEKS2)
    ax.set_xticks(x, kategori)
    if n > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=n)


def grafik(tampilkan=False):
    """Membuat seluruh grafik hasil ke data/laporan/. Mengembalikan daftar berkas grafik."""
    matplotlib, plt = _plt()
    LAPORAN.mkdir(parents=True, exist_ok=True)
    with open(MODEL / "hasil_skenario.json") as f:
        h = json.load(f)
    with open(MODEL / "hasil_nonfungsional.json") as f:
        nf = json.load(f)
    pilih_ = h["terpilih"]; o = h.get("optimal")
    THETA = f"{pilih_['theta']:.2f}".replace(".", ",")
    KOMA = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    berkas = []

    def simpan(fig, nama):
        fig.tight_layout(); fig.savefig(LAPORAN / nama, dpi=150, metadata={"Software": None})
        berkas.append(LAPORAN / nama)
        if tampilkan:
            plt.show()
        plt.close(fig)

    # Varians per frame v(t) templat gabungan (Gambar 16)
    t = np.load(MODEL / "templat_gabungan.npz")
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
    waktu = np.arange(251) * HOP / SR
    for k, ax in enumerate(axs.flat):
        ax.plot(waktu, t["v"][k], color="#1f4e79", lw=1.2)
        for a in t["posisi"][k]:
            ax.axvspan(a * HOP / SR, (a + L) * HOP / SR, color="#f4a261", alpha=0.35, lw=0)
        ax.set_title(KELAS[k].capitalize(), fontsize=11); ax.grid(alpha=0.3, lw=0.5)
        if k % 3 == 0:
            ax.set_ylabel("v(t)")
        if k >= 3:
            ax.set_xlabel("Waktu (detik)")
    simpan(fig, "grafik_varians.png")

    # Sebaran skor maksimum per kueri pada data uji (Gambar 19)
    sub = subset_n(pilih_["N"])
    z = muat_retrieve("uji_gabungan")
    dalam = np.array([k in KELAS for k in z["keluarga"]])
    skor = {"dtw": [], "konvolusi": []}
    for q in range(len(z["nama"])):
        _, _, pk = revise(z["label"][q][sub], z["s_dtw"][q][sub], z["s_konv"][q][sub], "gabungan", "overall", 0.7)
        skor["dtw"].append(pk["dtw"].max()); skor["konvolusi"].append(pk["konvolusi"].max())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (nama, judul) in zip(axs, [("dtw", "Skor DTW maksimum"), ("konvolusi", "Skor konvolusi maksimum")]):
        s = np.array(skor[nama])
        bins = np.linspace(min(s.min(), 0.2), 1.0, 33)
        ax.hist(s[dalam], bins=bins, density=True, alpha=0.6, color="#1f4e79", label="Enam kelas (1.200)")
        ax.hist(s[~dalam], bins=bins, density=True, alpha=0.6, color="#e76f51", label="Di luar kelas (100)")
        for th in (0.6, 0.7, 0.8):
            ax.axvline(th, color="black", ls="--", lw=0.8)
        ax.set_title(judul); ax.set_xlabel("Skor"); ax.set_ylabel("Kepadatan"); ax.grid(alpha=0.3, lw=0.5)
        ax.legend(fontsize=9, loc="upper left")
    simpan(fig, "grafik_sebaran_skor.png")

    # Skenario 1
    s1 = h["skenario1"]; teknik = list(s1)
    nama_t = {"dtw": "DTW", "konvolusi": "Konvolusi", "gabungan": "DTW + konvolusi\n(overall pick)"}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    _batang(ax, [nama_t[x] for x in teknik], [[s1[x]["akurasi"] for x in teknik], [s1[x]["akurasi_tanpa_threshold"] for x in teknik]],
            ["Akurasi (θ = 0,70)", "Akurasi tanpa threshold"])
    _gaya_persen(matplotlib, ax, "Akurasi", 0.85)
    ax.set_title("Skenario 1: perbandingan teknik retrieval (validasi, gabungan, N = 48)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_skenario1.png")

    # Skenario 2
    s2 = h["skenario2"]; s2t = h.get("skenario2_teknik_tunggal", {})
    theta = ["0.60", "0.70", "0.80"]
    seri = [[s2[f"highest_{x}"]["akurasi_tujuh"] for x in theta], [s2[f"overall_{x}"]["akurasi_tujuh"] for x in theta]]
    nama = ["Gabungan, highest pick", "Gabungan, overall pick"]
    if s2t:
        seri.append([s2t[x]["akurasi_tujuh"] for x in theta]); nama.append("Konvolusi saja")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    _batang(ax, [f"θ = {x.replace('.', ',')}" for x in theta], seri, nama)
    _gaya_persen(matplotlib, ax, "Akurasi tujuh kelas", 0.65)
    ax.set_title("Skenario 2: metode revise dan threshold (validasi, N = 48)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_skenario2.png")

    # Skenario 3: akurasi dan waktu pada dua panel (bukan dua sumbu y)
    s3 = h["skenario3"]; Ns = [int(n) for n in s3]
    w = [nf["NF1"][f"gabungan_N{n}"]["rata"] for n in Ns]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    a1.plot(Ns, [s3[str(n)]["akurasi_tujuh"] for n in Ns], color=SERI[0], lw=2, marker="o", ms=8, zorder=3)
    for n in Ns:
        a1.annotate(_persen(s3[str(n)]["akurasi_tujuh"]), (n, s3[str(n)]["akurasi_tujuh"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5, color=_TEKS2)
    _gaya_persen(matplotlib, a1, "Akurasi tujuh kelas", 0.6)
    a1.set_title(f"Akurasi ({pilih_['teknik']}, θ = {THETA})", fontsize=11, color=_TEKS)
    a2.plot(Ns, w, color=SERI[0], lw=2, marker="o", ms=8, zorder=3)
    for n, x in zip(Ns, w):
        a2.annotate(f"{x:.3f}".replace(".", ","), (n, x), textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=8.5, color=_TEKS2)
    a2.set_ylim(0, max(w) * 1.3); a2.yaxis.set_major_formatter(KOMA); a2.set_ylabel("Detik per berkas")
    a2.grid(axis="y", color=_GRID, lw=0.8)
    a2.set_title("Waktu klasifikasi (NF1, gabungan)", fontsize=11, color=_TEKS)
    for a in (a1, a2):
        a.set_xticks(Ns); a.set_xlabel("N (kasus pembanding)")
    fig.suptitle("Skenario 3: pengaruh nilai N (validasi)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_skenario3.png")

    # Skenario 4 dan konfigurasi optimal (data uji)
    s4 = dict(h["skenario4"]); konf = list(KONFIGURASI_LAPORAN)
    if o:
        s4["optimal"] = o["uji"]; konf.append("optimal")
    label_k = {"mfcc": "MFCC saja", "sc": "Spectral Contrast\nsaja", "gabungan": "Gabungan",
               "optimal": "Teroptimasi\n(10 MFCC + SC)"}
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    _batang(ax, [label_k[k] for k in konf],
            [[s4[k]["akurasi"] for k in konf], [s4[k]["presisi_makro"] for k in konf], [s4[k]["recall_makro"] for k in konf]],
            ["Akurasi", "Presisi makro", "Recall makro"])
    _gaya_persen(matplotlib, ax, "Nilai", 1.0)
    ax.set_title("Skenario 4 dan konfigurasi teroptimasi (data uji)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_skenario4.png")

    # Matriks konfusi 7 x 7 untuk gabungan (laporan) dan optimal
    peta = matplotlib.colors.LinearSegmentedColormap.from_list("biru", ["#f4f8fd", "#2a78d6", "#0d3a73"])
    for kunci, M_, judul, nama_berkas in [("gabungan", h["skenario4"]["gabungan"]["matriks"], "konfigurasi gabungan (Bab IV)",
                                           "grafik_matriks_konfusi.png")] + \
            ([("optimal", o["uji"]["matriks"], "konfigurasi teroptimasi", "grafik_matriks_konfusi_optimal.png")] if o else []):
        M = np.array(M_); proporsi = M / M.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(7, 5.6))
        gbr = ax.imshow(proporsi, cmap=peta, vmin=0, vmax=1)
        ax.set_xticks(range(7), [k.capitalize() for k in KELAS] + ["Tidak\nDiketahui"], fontsize=9)
        ax.set_yticks(range(7), [k.capitalize() for k in KELAS] + ["Di Luar\nKelas"], fontsize=9)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9,
                        color="white" if proporsi[i, j] > 0.45 else _TEKS, fontweight="bold" if i == j else "normal")
        ax.spines[:].set_visible(False)
        cb = fig.colorbar(gbr, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
        cb.set_label("Proporsi per baris aktual")
        ax.set_title(f"Matriks konfusi 7 × 7 (data uji, {judul})", fontsize=11, color=_TEKS)
        simpan(fig, nama_berkas)

    # Akurasi per sumber bunyi
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    _batang(ax, ["Akustik", "Elektronik", "Sintetis"], [[s4[k]["akurasi_per_sumber"][s] for s in SUMBER] for k in konf],
            [label_k[k].replace("\n", " ") for k in konf])
    _gaya_persen(matplotlib, ax, "Akurasi", 1.0)
    ax.set_title("Akurasi per sumber bunyi (data uji)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_akurasi_sumber.png")

    # NF1: waktu klasifikasi terhadap N
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, k in enumerate([k for k in konf if f"{k}_N12" in nf["NF1"]]):
        w = [nf["NF1"][f"{k}_N{n}"]["rata"] for n in Ns]
        ax.plot(Ns, w, color=SERI[i], lw=2, marker="o", ms=8, label=label_k[k].replace("\n", " "), zorder=3)
        ax.annotate(f"{w[-1]:.3f}".replace(".", ","), (Ns[-1], w[-1]), textcoords="offset points", xytext=(8, -3),
                    fontsize=8.5, color=_TEKS2)
    ax.set_xticks(Ns); ax.set_xlabel("N (kasus pembanding)"); ax.set_ylabel("Detik per berkas")
    ax.set_ylim(0, None); ax.yaxis.set_major_formatter(KOMA); ax.grid(axis="y", color=_GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("NF1: rata-rata waktu klasifikasi per berkas (batas 5 detik)", fontsize=11, color=_TEKS)
    simpan(fig, "grafik_nf1_waktu.png")

    # Kalibrasi threshold konfigurasi optimal (data validasi)
    if o:
        kal = o["kalibrasi"]; th = [float(k) for k in kal]
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        for i, (kunci, nama) in enumerate([("akurasi_tujuh", "Akurasi tujuh kelas"), ("akurasi", "Akurasi enam kelas"),
                                           ("recall_penolakan", "Recall penolakan")]):
            ax.plot(th, [kal[k][kunci] for k in kal], color=SERI[i], lw=2, label=nama)
        ax.axvline(o["terpilih"]["theta"], color="#8a8984", ls="--", lw=1)
        _gaya_persen(matplotlib, ax, "Nilai", 1.0)
        ax.set_xlabel("Threshold θ"); ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.set_title(f"Kalibrasi threshold konfigurasi teroptimasi (validasi), terpilih θ = "
                     f"{o['terpilih']['theta']:.2f}".replace(".", ","), fontsize=11, color=_TEKS)
        simpan(fig, "grafik_kalibrasi_optimal.png")
    return berkas


# ---------------------------------------------------------------------------
# 10f. Dataset sintetis untuk uji portabilitas (NF6)
# ---------------------------------------------------------------------------
def buat_data_sintetis(tujuan):
    """Membuat dataset sintetis deterministik (188 berkas) di <tujuan>/data/.

    Untuk uji NF6, jalankan tahapan pembangunan basis kasus sampai skenario dengan
    variabel lingkungan CBR_ROOT=<tujuan> (diatur sebelum cbr_core diimpor), lalu bandingkan
    data/model/hasil_skenario.json antar sistem operasi.
    """
    tujuan = Path(tujuan); (tujuan / "data" / "audio").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t = np.arange(64000) / 16000
    baris = []

    def tulis(nama, x):
        with wave.open(str(tujuan / "data" / "audio" / f"{nama}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.clip(x, -1, 1) * 32000).astype("<i2").tobytes())

    for ki, k in enumerate(KELAS):
        for i in range(30):
            f0 = 110 * 2 ** (rng.integers(0, 24) / 12)
            harm = np.exp(-np.arange(1, 12) * (0.2 + 0.25 * ki))
            env = np.exp(-t * (0.5 + ki)) * (t < 3)
            x = sum(h * np.sin(2 * np.pi * f0 * (n + 1) * t) for n, h in enumerate(harm)) * env
            x = x + 0.01 * rng.standard_normal(len(t))
            nama = f"{k}_{i:03d}"; tulis(nama, x / np.abs(x).max())
            peran = "uji" if i < 6 else ("basis_validasi" if i < 10 else "basis")
            baris.append([nama, "train", k, SUMBER[i % 3], peran, 60, 100])
    for i in range(8):
        x = rng.standard_normal(64000) * np.exp(-t); nama = f"brass_{i}"; tulis(nama, x / np.abs(x).max())
        baris.append([nama, "train", "brass", "acoustic", "penolakan_validasi" if i < 4 else "penolakan_uji", 60, 100])
    with open(tujuan / "data" / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["nama", "partisi", "keluarga", "sumber", "peran", "pitch", "velocity"]); w.writerows(baris)
    return len(baris)
