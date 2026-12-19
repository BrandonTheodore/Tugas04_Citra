# Pengenalan Objek dengan Metode Klasik dan Deep Learning

Aplikasi berbasis Python ini mengenali gestur batu, gunting, dan kertas (3 kelas) serta kartu remi (52 kelas) dari citra. Setiap permasalahan dapat diselesaikan dengan metode klasik HOG-SVM atau deep learning YOLO11n dari GUI yang sama. GUI juga menjalankan deteksi YOLO11n secara real-time dari webcam atau berkas video.

## Dependensi dan cara menjalankan

Gunakan Python 3.12 dengan Tkinter dan [uv](https://docs.astral.sh/uv/getting-started/installation/) sebagai package manager. Pada Linux, Tkinter mungkin memerlukan paket sistem `python3-tk`. Library utama yang digunakan adalah OpenCV 4.12.0.88, NumPy 2.2.6, scikit-learn 1.7.2, Joblib 1.5.2, Pillow 11.3.0, Matplotlib 3.10.7, PyYAML 6.0.3, PyTorch 2.7.1, Torchvision 0.22.1, dan Ultralytics 8.3.230. Seluruh versi dikunci di `pyproject.toml` dan `uv.lock`.

Siapkan lingkungan Python dan buka GUI dari folder proyek.

```bash
uv sync --locked
uv run -m citra gui
```

1. Pilih **Permasalahan** dan **Metode**.
2. Klik **Buka citra** untuk memilih citra yang berisi satu gestur atau satu kartu.
3. Klik **Kenali**. GUI menampilkan citra asli, hasil pemrosesan, label prediksi, dan waktu pemrosesan. Metode klasik menampilkan area gestur atau kartu hasil koreksi perspektif, sedangkan YOLO menampilkan bounding box, label, dan confidence.
4. Untuk deteksi real-time, pilih **Permasalahan**, isi nomor **Kamera** (biasanya `0`), lalu klik **Mulai webcam**. Gunakan **Buka video** untuk berkas video. Klik **Hentikan** sebelum mengganti permasalahan.

YOLO berjalan di CPU secara bawaan. Untuk GPU NVIDIA, gunakan perintah berikut.

```bash
uv sync --locked --extra cuda
uv run --no-sync -m citra gui --device 0
```

## Model

Model tersimpan di `models/rock-paper-scissors/` dan `models/playing-cards/`, sehingga program dapat dijalankan tanpa pelatihan ulang. Setiap folder memuat:

- `classic.joblib`: SVM linear dan parameter metode klasik.
- `yolo.pt`: bobot YOLO11n hasil fine-tuning dari bobot umum COCO.
- `yolo.json`: ukuran masukan, confidence threshold, dan IoU threshold.

## Hasil pengujian

Pengujian memakai seluruh test set resmi. Waktu diukur di CPU pada perangkat yang sama, tanpa waktu pemuatan model.

| Permasalahan | Metode | Accuracy | Macro F1 | Rata-rata waktu | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Gestur (69 citra) | HOG-SVM | 63,77% | 63,11% | 54,27 ms | - | - |
| Gestur (69 citra) | YOLO11n | 91,30% | 92,62% | 32,29 ms | 0,911 | 0,591 |
| Kartu remi (520 citra) | HOG-SVM | 90,19% | 91,23% | 16,70 ms | - | - |
| Kartu remi (520 citra) | YOLO11n | 99,81% | 99,81% | 39,27 ms | 0,995 | 0,979 |

Metrik lengkap, prediksi per citra, confusion matrix, dan contoh hasil tersedia di `hasil/<permasalahan>/<metode>/`.

## Citra dan video tambahan

Pengujian tambahan memakai video 640 × 480, 20 FPS, yang dibuat dari beberapa citra test set resmi, bukan dari sumber luar. Kondisi yang diuji adalah normal, redup, miring, jauh, perubahan latar, dan gerak (blur). Hasilnya terpisah dari tabel di atas.

Video dibuat dan diuji dengan perintah berikut, setelah dataset diekstrak (lihat bagian berikutnya):

```bash
uv run -m citra.uji_video
```

Keluaran disimpan di `hasil/webcam/<permasalahan>/`: `masukan.mp4` (video uji, dapat dibuka lewat **Buka video**), `hasil.mp4`, `prediksi.csv`, `ringkasan.json`, dan folder `contoh`.

## Pelatihan dan evaluasi ulang (opsional)

1. Unduh [IF4073-Tugas4-Dataset.zip](https://drive.google.com/file/d/1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT/view) dan bobot awal [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) ke folder utama repositori.
2. Jalankan perintah berikut. Pelatihan YOLO di bawah memakai GPU NVIDIA; ganti dengan `--device cpu` jika tidak tersedia.

```bash
uv sync --locked --extra cuda
uv run --no-sync -m citra prepare IF4073-Tugas4-Dataset.zip
uv run --no-sync -m citra train-classic
uv run --no-sync -m citra train-yolo --task rock-paper-scissors --epochs 24 --device 0 --batch 16 --workers 3 --cache ram
uv run --no-sync -m citra train-yolo --task playing-cards --epochs 18 --device 0 --batch 16 --workers 2 --cache disk
uv run --no-sync -m citra calibrate --device 0
uv run --no-sync -m citra evaluate --device cpu
```

Pembagian train, valid, dan test mengikuti dataset resmi. `calibrate` memilih confidence threshold pada data validasi, sedangkan `evaluate` menguji kedua metode pada test set. Perintah pelatihan dan kalibrasi menimpa berkas di `models/`, dan evaluasi menimpa berkas di `hasil/`.

Catatan: model kartu remi yang disertakan dilatih dalam dua tahap karena pelatihan pertama terhenti, yaitu 13 epoch lalu 5 epoch lanjutan dengan learning rate 0,00025. Hasil pelatihan ulang dengan perintah di atas dapat sedikit berbeda. Konfigurasi kedua tahap tersimpan di `models/playing-cards/`.

## Anggota Kelompok

| NIM | Nama |
|---|---|
| 18223020 | Brandon Theodore Ferrinov |
| 18223132 | Muhammad Rafly Fauzan |
