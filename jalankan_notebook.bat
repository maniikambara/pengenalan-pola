@echo off
cd /d "%~dp0"
if exist .venv\terpasang_notebook.txt goto jalankan

echo Membuat lingkungan Python dan memasang paket (hanya pada pemakaian pertama)...
if exist .venv\Scripts\python.exe goto pasang
where python >nul 2>nul
if errorlevel 1 goto tanpa_python
python -m venv .venv
if errorlevel 1 goto gagal

:pasang
.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
if errorlevel 1 goto gagal
echo terpasang> .venv\terpasang_notebook.txt

:jalankan
.venv\Scripts\python.exe -m jupyter notebook
pause
exit /b 0

:tanpa_python
echo Python tidak ditemukan. Pasang Python 3.10 atau lebih baru, lalu jalankan berkas ini lagi.
pause
exit /b 1

:gagal
echo Pemasangan paket gagal. Periksa koneksi internet, lalu jalankan berkas ini lagi.
pause
exit /b 1
