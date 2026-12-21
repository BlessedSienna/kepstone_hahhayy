# Pengukuran Rate Watch Mekanikal dari Video

Prototipe desktop berbasis web ini menerima video watch dari kamera langsung atau file upload, mendeteksi dial dan jarum detik secara otomatis, lalu memperkirakan rate dalam satuan detik per hari (s/day). Alur ukur tidak memerlukan QR maupun pemetaan titik dial manual. Jika deteksi gagal, aplikasi menampilkan alasan dan saran perekaman.

Untuk mengukur rate, aplikasi memakai timestamp per frame sebagai durasi relatif, lalu melakukan regresi robust atas posisi jarum detik. Aplikasi memastikan gerak yang terbaca mencakup minimal satu putaran penuh, tanpa membutuhkan arah angka 12. Mode kamera langsung memakai timestamp PTS yang melekat pada frame WebRTC; bila PTS tidak tersedia atau tidak konsisten, aplikasi fallback ke clock monotonic server saat frame diterima. Mode upload memakai timestamp media video. Timestamp relatif ini bukan jam absolut NTP.

Satu rekaman sekitar satu menit dapat menghasilkan estimasi rate, tetapi ketidakpastiannya besar untuk penyimpangan kecil. Pada prototipe, ketidakpastian statistik untuk video satu menit diperkirakan sekitar ±40 sampai ±50 s/day dan perlu divalidasi dengan rekaman kamera nyata serta timegrapher pembanding.

## Alur aplikasi

1. Pengguna memilih kamera langsung untuk melihat preview, lalu merekam otomatis selama 70 detik, atau mengunggah video.
2. Aplikasi mencari watch/dial dan memperkirakan pusat serta radius secara otomatis.
3. Pelacak membaca posisi jarum detik di setiap frame yang dapat digunakan.
4. Regresi menghitung periode satu revolusi dari gerak jarum dan timestamp media, lalu menampilkan periode, rate, ketidakpastian, serta grafik diagnostik.

Rumus yang dipakai: `rate (s/day) = (60 / T_putaran - 1) × 86.400`, dengan `T_putaran` sebagai durasi terukur untuk satu putaran jarum detik.

Deteksi otomatis memakai model keypoint ONNX jika model tersedia, lalu mencoba deteksi lingkaran klasik. Jika keduanya gagal atau jarum tidak cukup terbaca, pengukuran ditolak dengan pesan untuk memperbaiki video.

## Tech stack

| Bagian | Teknologi | Dipakai untuk |
|---|---|---|
| Bahasa | Python 3.12 | seluruh aplikasi dan training |
| Computer vision | OpenCV (`opencv-python-headless`) | membaca video, HoughCircles, citra polar, penanda ArUco, menjalankan model ONNX lewat `cv2.dnn` |
| Numerik | NumPy, SciPy | operasi array dan regresi robust |
| Waktu pengukuran | timestamp media video / PTS frame WebRTC | durasi relatif per frame untuk estimasi rate |
| Antarmuka | Streamlit, streamlit-webrtc | kamera live, unggah video, dan grafik hasil |
| Grafik | Matplotlib | grafik error dan residual per frame |
| Test | pytest | test dengan video sintetis, tanpa internet |
| Training AI | Ultralytics YOLO11n-pose, Google Colab (GPU), Roboflow | melatih model keypoint dan mengekspornya ke ONNX |

Paket training (Ultralytics, Roboflow, onnx) tidak ada di `requirements.txt`. Aplikasi hanya membaca file ONNX, jadi tidak memerlukan PyTorch.

## Struktur repo

```
src/
├── app.py              # aplikasi Streamlit untuk analisis video otomatis
├── pipeline.py         # alur satu video: timestamp media, dial, jarum detik, regresi
├── capture/            # baca file video
├── reference/          # timestamp media sebagai durasi relatif
├── vision/             # dial, jarum detik, sudut, gerakan kamera, model keypoint
├── analysis/           # regresi, laju dua sesi, status COSC
└── ui/                 # unggah video dan tampilkan hasil analisis
ai/                     # dataset sintetis, konversi dataset publik, training, evaluasi, notebook Colab
tools/synthetic_watch.py  # generator video jam sintetis dengan laju yang diatur
tests/                  # test pytest
reports/                # hasil evaluasi model (JSON)
docs/                   # catatan teknis model AI
models/                 # file model ONNX (tidak disimpan di Git)
data/                   # video contoh, sesi tersimpan, dataset (tidak disimpan di Git)
```

## Model AI dan dataset

Model AI bersifat opsional. Tanpa file model, aplikasi memakai metode klasik di atas.

Untuk pilot model khusus Casio, dataset berlabel dan split sementara tersedia di `data/keypoints/casio/`; arsip upload Colab tersedia sebagai `data/keypoints/casio-training.zip`. Notebook langkah demi langkah ada di [ai/train_casio_colab.ipynb](ai/train_casio_colab.ipynb). Seluruh frame pilot berasal dari satu video, jadi hasil split belum mewakili rekaman baru.

Model `yolo11n-pose` mendeteksi satu kelas objek, yaitu jam (kotak casing), dan menandai lima keypoint:

| Keypoint | Arti |
|---|---|
| center | poros jarum |
| twelve | titik pada arah angka 12 |
| hour | ujung jarum jam |
| minute | ujung jarum menit |
| second | ujung jarum detik |

Model dan metode klasik saling melengkapi:

| Tugas | Dikerjakan oleh |
|---|---|
| Menemukan dial | model, lalu tepi dial dirapatkan secara klasik |
| Arah angka 12 | model pada putaran berapa pun, lalu dirapatkan ke indeks jam |
| Jarum detik | metode klasik, karena galatnya di bawah 0,1 derajat |
| Jarum jam dan menit | model untuk sudut kasar, jarum menit dirapatkan secara klasik |

Dengan jarum jam dan menit terbaca, selisih di atas 30 detik ikut terukur, dan dua sesi boleh berjarak lebih dari 12 jam.

### Dataset

| Dataset | Isi | Lisensi | Pemakaian |
|---|---|---|---|
| Sintetis (`ai/synth.py`) | citra jam acak: warna dial, bentuk indeks dan jarum, rotasi, kamera miring, pantulan, blur, noise | dibuat sendiri | training dan uji |
| [WatchHands](https://universe.roboflow.com/crashdebug/watchhands) versi 5 (Roboflow Universe) | 169 foto jam tangan dengan kotak jarum jam, menit, detik | CC BY 4.0 | training 119 foto, validasi 25, uji 25 |
| [Analog-Clock-Reader](https://universe.roboflow.com/huy-v4lfd/analog-clock-reader-uv0hp) (Roboflow Universe) | 237 citra jam dengan titik pusat, angka 12, ujung jarum jam dan menit | CC BY 4.0 | belum dipakai; bisa dikonversi dengan `ai/convert.py` |
| [It's About Time](https://charigyang.github.io/abouttime) (Yang dkk., CVPR 2022) | 4.472 citra jam dengan label jam:menit | repositori tanpa lisensi | hanya pembanding di laporan, tidak disebarkan |

Label citra sintetis dihitung dari geometri gambar, jadi selalu tepat. `ai/convert.py` mengubah kotak jarum dari dataset Roboflow menjadi keypoint poros dan ujung jarum. Keypoint yang tidak ada di sebuah dataset diberi visibilitas 0, sehingga tidak ikut dihitung saat training.

### Training dan hasil

Model `watchhands_v1` dilatih di Google Colab dengan GPU T4: citra 640 px, 80 epoch.

| Bagian | Sintetis | WatchHands | Jumlah |
|---|---|---|---|
| Training | 5.400 | 119 foto, masing-masing diulang 10 kali | 6.590 |
| Validasi | 600 | 25 | 625 |
| Uji | 300 (seed lain) | 25 | 325 |

WatchHands hanya berlabel kotak jarum, tanpa titik angka 12, jadi tidak bisa dipakai sendirian. Data sintetis mengajarkan arah 12 dan bentuk jam, WatchHands mengajarkan tampilan foto jam asli. Foto WatchHands diulang 10 kali supaya tidak tenggelam di antara citra sintetis. Pembagiannya dilakukan per foto asli, jadi salinan augmentasi Roboflow dari foto yang sama tidak muncul di training dan uji sekaligus. Ekspor ONNX-nya berukuran 11 MB. Inferensi lewat `cv2.dnn` sekitar 37 ms per frame 1280×720 di CPU laptop.

Hasil uji pada citra yang tidak dipakai saat training:

| Ukuran | 300 citra sintetis | 25 foto WatchHands |
|---|---|---|
| Jam terdeteksi | 100% | 96% |
| Galat pusat, median (pecahan radius) | 0,041 | 0,059 |
| Galat arah 12, median | 3,2° | tidak berlabel |
| Galat jarum menit, median | 3,0° | 5,9° |
| Galat jarum menit setelah dirapatkan, median | 1,6° | 3,8° |
| Jam:menit tepat dalam 5 menit | 90% | tidak dihitung |

Pada foto asli, 3 dari 22 bacaan jarum menit meleset lebih dari 140°, karena model kadang menukar jarum atau membaca ekor jarum sebagai ujungnya. Generator data sintetis, konversi dataset, langkah training, dan analisis lengkapnya ada di [docs/ai_keypoints.md](docs/ai_keypoints.md). Notebook training ada di `ai/train_colab.ipynb`.

Ultralytics berlisensi AGPL-3.0 dan hanya dipakai saat training.

## Instalasi

Perlu Windows, [Git](https://git-scm.com), Python 3.12, dan koneksi internet. Semua perintah dijalankan di PowerShell.

1. Ambil kode proyek. Untuk pertama kali:

   ```powershell
   git clone https://github.com/rfibyzan/watch-accuracy-cv.git
   cd watch-accuracy-cv
   ```

   Jika folder proyek sudah ada, masuk ke folder itu dan ambil versi terbaru:

   ```powershell
   git pull
   ```

2. Buat virtual environment dan pasang paket:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

   Perintah pertama cukup dijalankan sekali. Perintah kedua diulang setelah `git pull` jika `requirements.txt` berubah.

3. Pasang model AI. File model berukuran 11 MB, jadi tidak disimpan di Git, tetapi dilampirkan di [rilis v0.1](https://github.com/rfibyzan/watch-accuracy-cv/releases/tag/v0.1). Unduh ke `models\watch_keypoints.onnx`:

   ```powershell
   New-Item -ItemType Directory -Force models
   Invoke-WebRequest https://github.com/rfibyzan/watch-accuracy-cv/releases/download/v0.1/watch_keypoints_watchhands_v1.onnx -OutFile models\watch_keypoints.onnx
   ```

   Cukup sekali; `git pull` tidak menghapus file ini. Tanpa model, aplikasi tetap berjalan dengan deteksi klasik. Lokasi model lain bisa diatur lewat variabel lingkungan `WATCH_KEYPOINT_MODEL`.

4. Jalankan aplikasi:

   ```powershell
   .venv\Scripts\python -m streamlit run src/app.py
   ```

   Browser akan membuka `http://localhost:8501`. Tekan Ctrl+C di terminal untuk menutup aplikasi.

## Mencoba tanpa watch fisik

Video sintetis cukup untuk mencoba alur unggah video sampai rate tampil.

1. Buat satu video sintetis berlaju +8 s/d:

   ```powershell
   .venv\Scripts\python tools/synthetic_watch.py --out data/samples/pagi.mp4 --rate 8
   ```

2. Unggah `data/samples/pagi.mp4` di browser.
3. Tunggu deteksi dan analisis otomatis. Hasil rate yang tampil seharusnya mendekati +8 s/day; satu video pendek tetap memiliki ketidakpastian besar.

## Mengukur watch asli

Letakkan watch pada penyangga dan rekam seluruh dial secara stabil selama sekitar satu menit. Usahakan jarum detik terlihat tajam dan tidak tertutup pantulan atau jarum lain. Unggah video; aplikasi akan langsung mencoba memprosesnya tanpa klik kalibrasi. Hasil satu menit adalah perkiraan kasar, terutama untuk rate yang dekat nol.

## Ketelitian

Alur upload satu video saat ini menghasilkan rate langsung dari regresi posisi jarum terhadap timestamp media. Ketidakpastian yang dihitung prototipe untuk video satu menit masih sekitar ±40 sampai ±50 s/day. Ini bukan bukti akurasi terverifikasi pada kamera HP.

Uji historis pada alur dua sesi (sebelum antarmuka upload otomatis) menghasilkan +239,6 ±13,7 s/day untuk video simulasi +240 s/day dengan jarak 17 menit. Angka itu bukan validasi akurasi alur satu video yang sekarang.

## Batasan

- Jam harus memiliki jarum detik di tengah dial. Jarum detik kecil di sub-dial belum didukung.
- Mode upload hanya menghasilkan estimasi rate; tidak menghitung offset absolut terhadap NTP.
- Timestamp media bukan monotonic clock HP yang tercatat langsung. Transcoding, frame yang hilang, atau timestamp yang rusak dapat mengubah durasi yang dipakai.
- Watch harus memiliki jarum detik di tengah dial yang terlihat. Jarum detik kecil di sub-dial belum didukung.
- Aplikasi tidak lagi menyediakan koreksi manual. Jika deteksi otomatis gagal, rekam ulang dengan seluruh dial terlihat, fokus tajam, kontras cukup, dan kamera stabil.
- Model AI baru diuji pada 25 foto watch asli. Pengukuran kamera HP pada watch asli masih perlu divalidasi.
- Laju watch mekanikal dapat berubah menurut posisi dan sisa tenaga pegas; kondisi perekaman perlu dicatat dan dijaga konsisten saat validasi.

## Menjalankan test

```powershell
.venv\Scripts\python -m pytest -q
```

Test membuat video sintetisnya sendiri dan tidak memakai internet. Prosesnya sekitar 10 menit. Test akurasi memeriksa bahwa laju terukur dari video sintetis +5 s/d meleset kurang dari 1 s/d. Jika file model ada di `models/`, satu test tambahan memeriksa hal yang sama dengan model itu.

## Rencana berikutnya

Untuk aplikasi Android, simpan timestamp capture dari camera pipeline dan clock monotonic saat merekam; jangan mengandalkan timestamp hasil konversi video tanpa validasi. Sinkronisasi NTP/API dapat menjadi jangkar waktu kalender, tetapi laju tiap frame tetap perlu memakai timebase yang konsisten. Tahap riset berikutnya adalah validasi durasi satu menit dan perbandingan rate terhadap timegrapher.
