#!/bin/sh
# Menjalankan aplikasi di Linux atau macOS. Pemakaian pertama membuat .venv dan memasang paket.
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/terpasang_aplikasi.txt ]; then
    echo "Membuat lingkungan Python dan memasang paket (hanya pada pemakaian pertama)..."
    PY=$(command -v python3 || command -v python)
    if [ -z "$PY" ]; then
        echo "Python tidak ditemukan. Pasang Python 3.10 atau lebih baru, lalu jalankan berkas ini lagi."
        exit 1
    fi
    [ -x .venv/bin/python ] || "$PY" -m venv .venv || exit 1
    .venv/bin/python -m pip install -r requirements.txt || { echo "Pemasangan paket gagal. Periksa koneksi internet."; exit 1; }
    echo terpasang > .venv/terpasang_aplikasi.txt
fi
exec .venv/bin/python -m streamlit run app.py
