# Prototipe Sistem Pengukuran Jam Tangan Analog Berbasis Computer Vision dan AI

Proyek ini adalah prototipe sistem untuk menganalisis gerakan jarum jam tangan analog dari video. Computer vision mencari dial dan melacak jarum detik; regresi membandingkan gerak jarum dengan waktu pada tiap frame untuk memperkirakan **rate** dalam detik per hari (`s/day`). Model AI membantu menemukan posisi jam dan titik pusat dial.

Pada tahap ini, prototipe dikhususkan untuk mengukur rate **Casio MTP-1381D**. Dataset pilot dan konfigurasi model Casio dibuat untuk watch tersebut; performa pada model watch lain belum menjadi sasaran dan belum divalidasi.

Fokus implementasi saat ini adalah estimasi rate dari jarum detik. Aplikasi belum mengukur seluruh parameter timegrapher, seperti amplitude dan beat error, dan akurasi pada watch nyata belum divalidasi secara formal terhadap timegrapher.

## Cara kerja

Pengukuran dapat memakai kamera live di browser atau video yang diunggah. Pada kamera live, pengguna melihat preview, lalu menekan tombol rekam. Aplikasi merekam selama 70 detik dan memproses hasilnya. Pada mode upload, aplikasi menggunakan timestamp media yang tersimpan di video.

Pipeline analisis:

1. Membaca frame video dan timestamp per frame.
2. Menemukan casing/dial serta memperkirakan pusat jarum memakai model ONNX jika tersedia, lalu metode klasik sebagai fallback.
3. Mengubah area dial ke koordinat polar dan melacak jarum detik dari perubahan citra antar-frame.
4. Mengubah sudut jarum menjadi posisi detik dan merapikan lintasannya melewati satu putaran.
5. Menggunakan regresi robust untuk memperkirakan periode putaran dan rate.
6. Menampilkan hasil, ketidakpastian statistik, dan grafik diagnostik.

**Rate** dihitung dengan rumus:

`rate (s/day) = (60 / T_putaran - 1) × 86.400`

dengan `T_putaran` sebagai periode jarum detik dalam detik. Rate positif berarti watch terukur lebih cepat; rate negatif berarti lebih lambat.

Posisi awal jarum boleh di mana saja. Arah angka 12 tidak dibutuhkan untuk menghitung rate dari satu putaran jarum detik.

## Menjalankan aplikasi

Perlu Python 3.12 dan PowerShell di Windows. Dari folder proyek:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run src/app.py
```

Buka `http://localhost:8501`. Pilih **Kamera langsung** untuk melihat preview lalu merekam, atau **Unggah video** untuk menganalisis file video.

Izin kamera diperlukan untuk mode live. Pada host selain `localhost`, browser biasanya memerlukan koneksi HTTPS agar kamera dapat digunakan.

## Acuan waktu dan batas frame

- Kamera live memakai timestamp PTS yang diterima bersama frame WebRTC bila tersedia dan konsisten. Jika tidak, aplikasi memakai clock monotonic server saat frame diterima. Timestamp relatif ini bukan waktu absolut NTP.
- Video upload memakai timestamp media dari file. Transcoding atau timestamp yang tidak konsisten dapat memengaruhi hasil.
- Pembaca video membatasi analisis hingga sekitar 2.100 frame. Video yang lebih panjang dapat disampling, sehingga FPS analisisnya lebih rendah dari FPS sumber.
- Satu rekaman sekitar 70 detik cukup untuk melihat satu putaran, tetapi tidak cukup untuk menjamin pengukuran rate yang sangat dekat dengan nol. Perilaku jarum quartz yang melangkah dan interaksi dengan frame rate kamera dapat menambah ketidakpastian.

## Model AI dan dataset

Model pose ONNX bersifat opsional. Tanpa `models/watch_keypoints.onnx`, aplikasi masih dapat mencoba deteksi dial klasik. File `.onnx` dan dataset tidak disertakan di Git karena ukuran dan alasan penyimpanan.

Notebook untuk pilot model khusus Casio ada di [`ai/train_casio_colab.ipynb`](ai/train_casio_colab.ipynb). Dataset pilot saat ini terdiri dari 281 frame berlabel dari satu video: 211 training, 35 validation, dan 35 test. Pembagian dibuat sebagai blok waktu dari video yang sama. Ini hanya pemeriksaan awal, bukan bukti bahwa model akan bekerja baik pada rekaman atau watch lain.

Label pilot Casio memuat kotak casing tanpa crown dan titik pusat yang terlihat. Label titik jarum dan angka 12 belum tersedia pada dataset pilot tersebut. Karena itu pelacakan jarum detik utama masih mengandalkan metode klasik.

Untuk melatih model Casio di Google Colab:

1. Buka notebook training.
2. Siapkan ZIP dataset Casio berlabel secara lokal, lalu upload lewat Colab. Dataset dan arsip training tidak ikut disertakan di Git.
3. Jalankan sel-sel notebook untuk training dan ekspor ke ONNX.
4. Unduh `watch_keypoints.onnx` dan letakkan di `models/watch_keypoints.onnx`.

Notebook mengatur training dari checkpoint pose pretrained dengan resolusi 640 px dan hingga 80 epoch. Metrik split dataset Casio harus disebut sebagai hasil pilot satu video, bukan akurasi rate atau hasil generalisasi.

## Interpretasi hasil

Contoh hasil yang terlihat pada prototipe: periode sekitar `59,9660 detik`, estimasi `+48,9 s/day`, pembacaan jarum pada 93% frame, dan rentang statistik ±2σ sebesar `214,0 s/day`. Rentang yang lebar berarti pengukuran itu belum dapat memastikan rate watch sebenarnya; angka rate tersebut bukan hasil validasi akurasi.

R² yang tinggi menunjukkan titik-titik mengikuti tren regresi dengan baik, tetapi tidak membuktikan timestamp, skala waktu, atau rate itu akurat. Untuk menilai kualitas pengukuran, periksa juga ketidakpastian, keterbacaan frame, durasi, dan pembanding independen.

## Batasan dan validasi lanjutan

- Belum ada validasi rate kamera live pada watch nyata terhadap timegrapher terkalibrasi.
- Ketidakpastian satu rekaman pendek masih besar untuk target sekitar ±1 s/day.
- Kamera harus stabil, seluruh dial terlihat, fokus tajam, dan pantulan kaca minimal.
- Jarum detik harus berada di tengah dial; sub-dial belum didukung.
- Hasil dipengaruhi timestamp frame, frame yang terlewat, gerakan kamera/watch, dan pola langkah jarum.
- Pengujian pada watch mekanikal perlu mencatat posisi watch, kondisi wound, dan suhu agar percobaan dapat dibandingkan.

Langkah lanjutan adalah merekam lebih lama sambil mempertahankan FPS analisis yang memadai, mengulang pengukuran pada kondisi terkontrol, dan membandingkan hasil dengan timegrapher atau acuan lain. Durasi lebih panjang saja tidak otomatis memperbaiki hasil jika timestamp acuannya bias atau jumlah frame yang diproses terlalu dibatasi.

## Struktur proyek

```text
src/
├── app.py                 # aplikasi Streamlit
├── pipeline.py            # pipeline pengukuran video ke rate
├── capture/               # pembacaan dan perekaman frame
├── reference/             # timestamp video/WebRTC
├── vision/                # deteksi dial dan tracking jarum
├── analysis/              # regresi dan perhitungan rate
└── ui/                    # halaman dan grafik hasil
ai/
└── train_casio_colab.ipynb # notebook training pilot Casio
docs/                      # dokumentasi model
tests/                     # tes otomatis
```

## Menjalankan tes

```powershell
.venv\Scripts\python -m pytest -q
```

Tes memakai video sintetis untuk memeriksa modul capture, computer vision, regresi, dan pipeline. Hasil tes sintetis bukan validasi akurasi kamera pada watch nyata.
