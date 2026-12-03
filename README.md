# Sistem Klasifikasi Instrumen Musik berbasis CBR dan Template Matching

Project Kelompok 5, Informatika Universitas Udayana (laporan *Project Based* tahap lanjut). Sistem mengklasifikasikan satu berkas audio WAV ke dalam enam keluarga instrumen NSynth (*keyboard*, *mallet*, *guitar*, *flute*, *bass*, *reed*) dari tiga sumber bunyi (akustik, elektronik, sintetis), atau menandainya "Tidak Diketahui". Klasifikasi mengikuti siklus *Case-Based Reasoning* (retrieve, reuse, revise, retain). Kemiripan diukur dengan *Dynamic Time Warping* (DTW) dan konvolusi (korelasi silang ternormalisasi) pada fitur MFCC dan *Spectral Contrast*.

Sesuai NF8, seluruh proses inti ditulis sendiri: FFT radix-2, filter mel, DCT, MFCC, *Spectral Contrast*, DTW, templat kelas, konvolusi, *reuse*, *revise*, dan *retain*. numpy hanya dipakai sebagai struktur larik dan operasi aritmetika dasar per elemen.

## Struktur project

| Berkas | Isi |
| --- | --- |
| `cbr_core.py` | Modul inti, satu-satunya sumber logika: praproses (F1), ekstraksi fitur (F2), DTW, templat kelas (F3), *retrieve*, *reuse*, *revise* (F4 sampai F6), basis data SQLite tujuh entitas ERD, *retain* dan hak akses (F7, F9), metrik evaluasi (F8), serta seluruh tahapan *offline* dan grafik |
| `01_persiapan_data.ipynb` | Pemilihan dan pembagian 6.200 sampel NSynth, `data/manifest.csv` (subbab 3.1) |
| `02_ekstraksi_fitur_dan_template.ipynb` | Ekstraksi fitur, normalisasi, 18 templat kelas, basis kasus, pengisian SQLite (UC7) |
| `03_klasifikasi_cbr.ipynb` | Contoh siklus CBR dan *retrieve* massal data validasi dan data uji |
| `04_evaluasi_kinerja.ipynb` | Skenario 1 sampai 4, NF, *black box*, analisis, grafik (Bab IV) |
| `app.py` | Aplikasi web Streamlit: halaman Klasifikasi dan Evaluasi Kinerja (subbab 3.3.6) |
| `requirements.txt` | Paket aplikasi (numpy, streamlit); dipakai juga oleh Streamlit Community Cloud |
| `requirements-notebook.txt` | Paket aplikasi + notebook (pandas, matplotlib, jupyter) |
| `jalankan_aplikasi.bat`, `jalankan_aplikasi.sh` | Menyiapkan `.venv` pada pemakaian pertama lalu membuka aplikasi (Windows, Linux/macOS) |
| `jalankan_notebook.bat` | Menyiapkan `.venv` pada pemakaian pertama lalu membuka Jupyter |
| `.streamlit/` | Tema dan batas unggah 5 MB (`config.toml`), contoh *secrets* (`secrets.toml.example`) |
| `data/` | Model, berkas contoh, dataset, dan grafik (lihat di bawah) |

## Kebutuhan

- Windows atau Linux, CPU tanpa GPU.
- Python 3.10 atau lebih baru (dikembangkan pada Python 3.14.7, numpy 2.5.4, pandas 3.1.1, Streamlit 1.67.0, matplotlib 3.11.2).
- Aplikasi saja: `requirements.txt`. Notebook: `requirements-notebook.txt`.

## Menjalankan aplikasi (paling cepat)

1. Ekstrak zip project, lalu klik dua kali `jalankan_aplikasi.bat` (Windows). Pada pemakaian pertama berkas ini membuat `.venv` dan memasang paket (perlu internet).
2. Aplikasi terbuka di http://localhost:8501. Tambahkan `--server.address 0.0.0.0` pada perintah di `.bat` untuk akses dari jaringan lokal.

Linux atau macOS: `sh jalankan_aplikasi.sh`.

### Paket siap pakai untuk dibagikan

`dist/pengenalan-pola-siap-pakai.zip` hanya berisi kode aplikasi (`app.py`, `cbr_core.py`, peluncur, `requirements.txt`, `.streamlit/`) dan model (`data/model/` tanpa `fitur_mentah.npz`). Dataset, audio, notebook, riwayat pengujian, dan basis data SQLite tidak disertakan; basis data dibuat otomatis saat aplikasi pertama kali dijalankan. Penerima cukup mengekstrak zip lalu menjalankan `jalankan_aplikasi.bat` atau `jalankan_aplikasi.sh`.

Folder `data/model/` sudah berisi seluruh model dan hasil evaluasi, sehingga aplikasi langsung dapat dipakai tanpa dataset. Tujuh berkas contoh (enam kelas dan satu *brass* di luar kelas) ada di `data/contoh/` dan dapat dipilih langsung di aplikasi.

### Peran pengguna

- **Pengguna**: mengunggah berkas, mengatur konfigurasi, menjalankan klasifikasi, melihat hasil dan riwayat (UC1 sampai UC5).
- **Peneliti** (masuk dengan kode akses di sidebar): seluruh hak Pengguna, ditambah konfirmasi label dan "Simpan ke Case Base" (*retain*) serta halaman Evaluasi Kinerja (UC6 sampai UC9).

Kode akses Peneliti dibaca dari variabel lingkungan `CBR_KODE_PENELITI`, lalu dari `.streamlit/secrets.toml`. Bila keduanya tidak ada, kode bawaannya `peneliti` dan aplikasi menampilkan peringatan.

## Deploy ke Streamlit Community Cloud

1. Unggah project ke repositori GitHub (publik atau privat). `.gitignore` sudah mengatur isinya: kode, notebook, `data/model/` (tanpa `fitur_mentah.npz`), `data/contoh/`, dan `data/manifest.csv` ikut; dataset NSynth, `data/audio/`, `.venv`, basis data SQLite, dan kasus *retain* tidak ikut. Ukuran repositori sekitar 140 MB.
   ```
   git add -A
   git commit -m "Siap deploy"
   git push
   ```
   Berkas model yang lebih besar dari 90 MB disimpan sebagai beberapa bagian `basis_x.npz.001`, `.002`, dan seterusnya agar tidak melewati batas 100 MB per berkas GitHub; `cbr_core.muat_npz` menyatukannya kembali saat dimuat. Git LFS tidak diperlukan.
2. Buka https://share.streamlit.io, pilih **Create app**, lalu pilih repositori, *branch*, dan *main file path* `app.py`.
3. Di **Advanced settings**, pilih Python 3.12 (atau versi terbaru yang tersedia) dan isi **Secrets**:
   ```
   CBR_KODE_PENELITI = "kode-rahasia-anda"
   ```
4. Klik **Deploy**. Pemuatan pertama membaca seluruh basis kasus (sekitar 130 MB di memori) dan memerlukan beberapa detik.

Catatan untuk Streamlit Community Cloud:

- Sistem berkas aplikasi tidak permanen. Riwayat pengujian (`cbr.sqlite`) dan kasus hasil *retain* hilang saat aplikasi dimulai ulang atau tidur. Model bawaan tidak terpengaruh.
- Halaman Evaluasi Kinerja memakai skor *retrieve* tersimpan di `data/model/retrieve/`, sehingga tidak memerlukan dataset.
- Notebook tidak dijalankan di cloud. Jalankan notebook di komputer lokal.

## Menjalankan notebook (membangun ulang)

| No | Langkah | Cara | Keterangan |
| --- | --- | --- | --- |
| 1 | Menyiapkan lingkungan | `jalankan_notebook.bat` atau `python -m pip install -r requirements-notebook.txt` | Sekali saja |
| 2 | Mengumpulkan data | Notebook 01 | Memilih dan menyalin 6.200 berkas ke `data/audio/`; perlu dataset NSynth |
| 3 | Membangun basis kasus | Notebook 02 | Ekstraksi fitur beberapa menit (sekali), basis kasus kurang dari satu menit |
| 4 | *Retrieve* massal | Notebook 03 | Skor yang sudah ada tidak dihitung ulang |
| 5 | Evaluasi dan grafik | Notebook 04 | Hasil di `data/model/hasil_*.json`, grafik di `data/laporan/` |

Jumlah proses paralel mengikuti jumlah inti CPU (paling banyak 8 untuk *retrieve* massal, karena setiap proses memuat seluruh basis kasus).

## Data

Dataset NSynth (https://magenta.tensorflow.org/datasets/nsynth) diletakkan di `data/nsynth-train.jsonwav/`:

```
data/nsynth-train.jsonwav/
├── nsynth-train/  (examples.json, audio/)
├── nsynth-valid/  (examples.json, audio/)
└── nsynth-test/   (examples.json, audio/)
```

Folder `audio/` setiap partisi cukup berisi 6.200 berkas terpilih beserta `examples.json` lengkap agar notebook 01 memberi hasil identik. Mengubah *seed*, jumlah sampel, atau keluarga instrumen memerlukan NSynth lengkap. Lokasi lain dapat ditunjuk dengan variabel lingkungan `NSYNTH_DIR`. Bila folder partisi tidak ada, notebook 01 mengunduh partisi *valid* dan *test* dari Magenta; untuk *train*, `examples.json` harus tersedia lewat variabel `NSYNTH_TRAIN_JSON`.

Pemilihan sampel memakai *seed* 42: 1.000 berkas per kelas (800 basis kasus, 200 data uji, terstratifikasi kelas dan sumber bunyi) dan 200 berkas penolakan (*brass*, *organ*, *string*, *synth lead*; 100 validasi, 100 uji). Dari 800 basis kasus per kelas, 80 dipakai sebagai data validasi *leave-one-out*.

| Lokasi | Isi |
| --- | --- |
| `data/manifest.csv`, `data/ketersediaan.json` | Daftar 6.200 berkas beserta peran, dan ketersediaan per sumber bunyi |
| `data/contoh/` | Tujuh berkas contoh dari data uji untuk aplikasi: satu per kelas dan satu *brass* di luar kelas, dipilih dari berkas yang diklasifikasikan benar agar demonstrasi menunjukkan keenam kelas dan penolakan |
| `data/audio/` | 6.200 berkas WAV terpilih (dibuat notebook 01) |
| `data/model/fitur_mentah.npz` | MFCC 10 x 251 dan *Spectral Contrast* 7 x 251 untuk 6.200 berkas (dibuat notebook 02) |
| `data/model/normalisasi.npz` | Rata-rata dan simpangan baku dari 4.800 kasus basis |
| `data/model/templat_{mfcc,sc,gabungan}.npz` | Rata-rata urutan kelas, posisi tiga segmen, varians per frame (6 kelas per konfigurasi) |
| `data/model/basis_{mfcc,sc,gabungan}.npz` | 4.800 kasus: tiga segmen 60 x *C*, vektor pra seleksi beserta statistik standardisasinya, label |
| `data/model/retrieve/` | Skor *retrieve* massal (*N* = 96) data validasi dan data uji |
| `data/model/cbr.sqlite` | Tujuh tabel ERD (dibuat otomatis bila belum ada) |
| `data/model/retain/` | Kasus baru hasil *retain* (dibuat saat pertama kali ada *retain*) |
| `data/model/hasil_*.json` | Hasil skenario (termasuk kalibrasi threshold), *black box*, non-fungsional, analisis |
| `data/laporan/` | Grafik hasil (dibuat notebook 04) |

## Metode

Ketiga konfigurasi fitur memakai metode yang sama. Seluruh pengaturan dipilih pada data validasi; data uji hanya dipakai untuk pelaporan akhir.

| Bagian | Pengaturan |
| --- | --- |
| Fitur | 10 koefisien MFCC orde rendah dan/atau 7 nilai *Spectral Contrast* per frame. Koefisien MFCC orde tinggi lebih banyak membawa informasi nada (*pitch*) daripada warna bunyi |
| Pra seleksi | Vektor ringkas diperkaya: rata-rata, simpangan baku, rata-rata lima fase nada, rata-rata besar delta, dan delta *attack*; distandarkan dengan statistik basis kasus lalu dinormalkan ke panjang satu |
| Segmen | Tiga segmen 60 frame pada posisi tetap frame 0, 95, dan 191 (awal, tengah, akhir nada), dipotong langsung tanpa penyelarasan |
| Pembanding | 8 kasus per kelas (*N* = 48) |
| Skor DTW | 1 / (1 + D(n, m) / ((n + m) √C)), dinormalisasi per dimensi |
| Konvolusi | Korelasi silang ternormalisasi, segmen kasus digeser penuh sepanjang kueri |
| *Overall pick* | Rata-rata skor kelas DTW dan konvolusi, lalu threshold θ pada skor akhir. *Highest pick* (skor yang lebih besar) tetap tersedia untuk Skenario 2 |
| Threshold | Dikalibrasi 0,50 sampai 0,95 (langkah 0,01) pada data validasi dengan kriteria akurasi tujuh kelas |

| Konfigurasi | Dimensi |
| --- | --- |
| `mfcc` | 10 |
| `sc` | 7 |
| `gabungan` | 17 (bawaan aplikasi) |

## Hasil utama

Pengaturan terpilih pada data validasi: konfigurasi gabungan, DTW + konvolusi, *overall pick*, θ = 0,85, *N* = 48.

Data validasi (Skenario 1, gabungan, *N* = 48, tanpa threshold):

| Teknik | Akurasi | Presisi makro | Recall makro |
| --- | --- | --- | --- |
| DTW saja | 80,2% | 66,5% | 80,2% |
| Konvolusi saja | 75,4% | 62,4% | 75,4% |
| DTW + konvolusi (*overall pick*) | 82,3% | 68,0% | 82,3% |

Presisi makro tanpa threshold lebih rendah karena 100 berkas di luar kelas ikut terklasifikasi ke salah satu dari enam kelas. Kalibrasi threshold (Skenario 2) memilih θ = 0,85 untuk *overall pick* (akurasi tujuh kelas 70,0%) dan θ = 0,91 untuk *highest pick* (64,3%). Skenario 3 memilih *N* = 48.

Data uji (Skenario 4, θ = 0,85, *N* = 48):

| Konfigurasi fitur | Akurasi | Tanpa threshold | Presisi makro | Recall makro | Recall penolakan | Penolakan keliru |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC saja (10 koefisien) | 75,7% | 79,5% | 76,3% | 75,7% | 27,0% | 7,3% |
| *Spectral Contrast* saja | 69,8% | 73,5% | 70,4% | 69,7% | 22,0% | 7,6% |
| Gabungan (10 MFCC + SC) | 73,5% | 80,2% | 77,3% | 73,5% | 33,0% | 11,2% |

Gabungan dipilih berdasarkan data validasi (akurasi tujuh kelas 70,0%, MFCC saja 67,6%). Pada data uji urutannya terbalik tipis (MFCC saja 71,9%, gabungan 70,4%) karena MFCC saja menolak lebih sedikit kasus enam kelas. Uji McNemar eksak menunjukkan selisih MFCC saja dan gabungan tidak bermakna, baik pada data validasi (p = 0,109) maupun data uji (p = 0,113), sehingga keduanya setara; *Spectral Contrast* saja lebih rendah secara bermakna (p < 0,01). Tanpa threshold, gabungan tetap yang paling akurat pada data uji (80,2%). Waktu klasifikasi gabungan sekitar 0,15 detik per berkas (*N* = 48).

*Black box*: 22 dari 22 skenario lulus. Skenario 12 menguji aturan threshold secara fungsional: lima sinyal yang jelas bukan instrumen (derau, sinus konstan, *chirp*, gelombang persegi) harus ditandai "Tidak Diketahui", dan pada 100 berkas penolakan uji setiap skor di bawah threshold harus ditolak. Berapa banyak instrumen di luar kelas yang tertolak adalah ukuran kinerja, bukan syarat lulus uji fungsional: recall penolakan 33% (33 dari 100 berkas *brass*, *organ*, *string*, *synth lead*), karena skor instrumen di luar kelas tumpang-tindih dengan skor enam kelas (AUC penolakan 0,78).

## Uji portabilitas (NF6)

`cbr_core.buat_data_sintetis("uji_portabilitas")` membuat 188 berkas sintetis deterministik. Jalankan tahapan basis kasus sampai skenario dengan variabel lingkungan `CBR_ROOT=uji_portabilitas` (diatur sebelum `cbr_core` diimpor), lalu bandingkan `uji_portabilitas/data/model/hasil_skenario.json` antar sistem operasi.

## Reproduksibilitas

Seluruh pengambilan acak memakai *seed* tetap. Menjalankan ulang notebook 01 sampai 04 dari dataset lokal menghasilkan manifest, templat, basis kasus, dan angka evaluasi yang sama. Waktu proses (NF1 dan NF3) dapat sedikit berbeda antar eksekusi.

Penjumlahan float32 bergantung pada susunan memori larik. Fitur hasil ekstraksi langsung dan fitur yang dimuat dari `fitur_mentah.npz` tersusun berbeda, sehingga `bangun_basis_kasus` dan `statistik_normalisasi` selalu menyamakan susunannya dengan hasil ekstraksi langsung. Dengan begitu normalisasi, templat, dan basis kasus identik, baik fitur diekstrak ulang maupun dimuat dari *cache*.
