# Pengenalan Objek IF4073

Aplikasi desktop Python untuk mengenali gestur **batu, gunting, kertas** dan **52 kartu remi** dari citra. Deteksi YOLO11n juga dapat dijalankan secara real-time dari webcam atau video.

## Menjalankan aplikasi

Gunakan Python 3.12 (eksperimen memakai 3.12.5) dengan Tkinter dan [uv](https://docs.astral.sh/uv/getting-started/installation/). Pada Linux, Tkinter bisa memerlukan paket sistem `python3-tk` yang cocok dengan interpreter. Jalankan dari akar proyek.

```bash
uv sync --locked
uv run --no-sync -m citra gui
```

**Citra.** Klik **Buka citra**, pilih permasalahan dan metode, lalu klik **Kenali**. Metode klasik menampilkan area gestur atau kartu hasil koreksi perspektif.

**Webcam.** Pilih **Batu, gunting, kertas** atau **Kartu remi**, isi nomor kamera (biasanya **0**), lalu klik **Mulai webcam**. Aplikasi memilih YOLO11n otomatis. Tampilan kanan menunjukkan kotak untuk tiap deteksi, label, dan confidence. Panel bawah menampilkan prediksi dengan confidence tertinggi serta waktu inferensi per frame. Indikator FPS menghitung frame hasil deteksi yang tampil. Klik **Hentikan** untuk melepaskan kamera, lalu pilih permasalahan lain jika ingin mengganti model. Jika kamera gagal dibuka, periksa izin kamera Windows atau coba nomor kamera lain.

**Video.** Pilih permasalahan, lalu klik **Buka video**. Untuk mencoba replikasi uji, pilih `masukan.mp4` dari `hasil/webcam/rock-paper-scissors/` atau `hasil/webcam/playing-cards/` sesuai model yang dipilih. Alur deteksi sama dengan webcam.

Jika `uv` global belum terpasang dan menggunakan workspace ini, PowerShell bisa menjalankan uv lokal dari folder proyek:

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD 'tmp/uv-run'
& '.\.dev-tools\bin\uv.exe' run --no-sync -m citra gui
```

CPU adalah perangkat bawaan. Untuk inferensi di GPU NVIDIA dengan lingkungan CUDA yang sudah dipasang, tambahkan `--device 0` setelah `gui`.

Dependensi utama yang terkunci adalah OpenCV 4.12.0.88, NumPy 2.2.6, scikit-learn 1.7.2, Joblib 1.5.2, Pillow 11.3.0, PyTorch 2.7.1, Torchvision 0.22.1, dan Ultralytics 8.3.230. GUI menggunakan Tkinter. Lihat [pyproject.toml](pyproject.toml) dan [uv.lock](uv.lock) untuk resolusi dependensi.

## Model dan hasil

- `models/<permasalahan>/classic.joblib` memuat SVM dan konfigurasi klasik.
- `models/<permasalahan>/yolo.pt` memuat bobot YOLO11n hasil fine-tuning. `yolo.json` memuat ambang inferensi yang dipilih dari validasi. Setiap subfolder juga memuat argumen dan riwayat pelatihan YOLO.
- `hasil/<permasalahan>/<metode>/` memuat metrik, CSV prediksi per citra, matriks kebingungan dalam CSV dan PNG, dan contoh citra uji beranotasi.
- `hasil/webcam/<permasalahan>/` memuat video uji terkendali `masukan.mp4`, video deteksi `hasil.mp4`, prediksi per frame, dan contoh keberhasilan serta kesalahan. `hasil/webcam/pemutaran-gui.json` mencatat pengukuran pemutaran di GUI.

Seluruh eksperimen menggunakan split resmi. Contoh dalam hasil berasal dari split uji resmi dan tidak membutuhkan data eksternal.

## Pengujian webcam dan video

Uji tambahan memutar klip 640 × 480 pada 20 FPS dengan variasi pencahayaan redup, rotasi, jarak, perubahan latar, dan blur gerak. Klip dibuat dari citra uji resmi untuk memberi label yang konsisten pada setiap frame. Variasi video dihitung terpisah dari pengujian dataset wajib. Kamera fisik indeks 0 tidak dapat dibuka di perangkat uji, sehingga pengujian kondisi dilakukan melalui pemutaran video di GUI. Pengukuran inferensi dan pemutaran GUI dilaporkan terpisah.

Untuk mengulangi pengujian video setelah ekstraksi dataset resmi:

```bash
uv run --no-sync -m citra.uji_video
```

## Mengulangi pelatihan dan evaluasi

Unduh [arsip resmi IF4073](https://drive.google.com/file/d/1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT/view) ke akar proyek. Folder data dihasilkan dari arsip dengan keanggotaan split yang sama.

```bash
uv run --no-sync -m citra prepare IF4073-Tugas4-Dataset.zip
uv run --no-sync -m citra train-classic
```

Untuk pelatihan NVIDIA CUDA 12.8 pada Windows dan Linux, jalankan `uv sync --locked --extra cuda`. Setel `--device cpu` bila memakai CPU. Gunakan [bobot COCO umum YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) sebagai inisialisasi. Simpan di akar proyek sebagai `yolo11n.pt`. Nilai `--epochs`, `--batch`, dan opsi lain yang dipakai dalam eksperimen tersedia pada `yolo-args.yaml` untuk masing-masing model.

```bash
uv run --no-sync -m citra train-yolo --task rock-paper-scissors --epochs 24 --device 0 --batch 16 --workers 3 --cache ram
uv run --no-sync -m citra train-yolo --task playing-cards --epochs 18 --device 0 --batch 16 --workers 2 --cache disk
uv run --no-sync -m citra calibrate --device 0
uv run --no-sync -m citra evaluate --device cpu
```

`calibrate` memilih ambang YOLO pada split validasi. `evaluate` memakai semua citra uji, memisahkan metrik klasifikasi dari mAP deteksi, dan mengulang protokol waktu yang sama untuk kedua metode. Hasil per citra dan matriks menyertakan kegagalan pengenalan. Folder `runs/` menampung log, checkpoint pelatihan, dan versi `data.yaml` dengan jalur lokal.

Eksperimen kartu memulai pelatihan dengan cache RAM dan empat worker. Pada epoch ke-14, Windows kehabisan RAM ketika membuat ulang pemuat data. Percobaan lanjut dengan cache disk menghasilkan loss non-finite. Tahap lanjutan dimulai lagi dari bobot valid epoch ke-13 selama lima epoch dengan optimizer AdamW baru, learning rate 0,00025, cache disk, dua worker, dan presisi penuh. Checkpoint akhir dipilih berdasarkan mAP50–95 pada validasi. Perintah di atas menjalankan konfigurasi dasar dengan cache disk sejak awal.

## Laporan

Isi [laporan/identitas.toml](laporan/identitas.toml) dengan identitas, foto, tautan repositori, dan pembagian tugas. Jalur foto dihitung relatif terhadap akar proyek. Isi dan tanda tangani pernyataan setelah memastikan isinya sesuai kontribusi kelompok. Untuk memperbarui PDF:

```bash
uv sync --locked --extra laporan
uv run --no-sync -m laporan.buat
```

PDF dihasilkan di `output/pdf/`. Nama akhirnya mengikuti NIM dari berkas identitas. [laporan/analisis.toml](laporan/analisis.toml) memuat catatan yang terkait dengan contoh prediksi pada laporan.
