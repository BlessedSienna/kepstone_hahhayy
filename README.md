# Pengukuran Akurasi Jam Tangan Analog

Aplikasi ini mengukur seberapa tepat jam tangan analog dibandingkan dengan waktu NTP, yaitu waktu internet yang bersumber dari jam atomik. Anda merekam jam dengan HP di samping layar laptop, lalu mengunggah videonya.

Hasilnya dua angka:

- Selisih, misalnya +12,4 detik: jam lebih cepat 12,4 detik dari NTP saat direkam. Cukup satu rekaman 1 menit.
- Laju, misalnya +6,2 s/d: jam bertambah cepat 6,2 detik per hari. Perlu dua rekaman berjarak beberapa jam.

Ini prototipe tahap pertama untuk proyek capstone. Pengujian sejauh ini memakai video sintetis, rekaman layar, dan 25 foto jam asli untuk model AI. Pengukuran jam asli dengan kamera HP belum dilakukan.

## Cara kerja

```mermaid
flowchart LR
    NTP[Server NTP] --> Layar[Kode waktu di layar laptop]
    Layar --> Video[Video HP]
    Jam[Jam analog] --> Video
    Video --> Waktu[Waktu NTP tiap frame]
    Video --> Dial[Dial dan arah 12]
    Dial --> Jarum[Sudut jarum detik]
    Waktu --> Regresi[Regresi linear]
    Jarum --> Regresi
    Regresi --> Selisih[Selisih per sesi]
    Selisih -->|dua sesi| Laju[Laju s/d]
```

### 1. Waktu acuan

Laptop menanyakan waktu ke server NTP `id.pool.ntp.org` dan `time.google.com`, lalu menghitung selisih jam laptop terhadap NTP. Halaman Kode Waktu memakai selisih itu untuk menampilkan kode waktu di layar: 48 bit waktu Unix dalam milidetik dan CRC-16, disusun dalam grid 8×8 dan diapit empat penanda ArUco. Kode berganti setiap 100 ms.

Kode itu ikut terekam di video bersama jam. Saat video diproses, OpenCV menemukan penanda ArUco, membaca kodenya, dan memberi setiap frame waktu NTP. Karena waktu acuan ada di dalam video, hasilnya tidak bergantung pada jam HP, dan video slow-mo juga bisa dipakai.

Ada dua sumber waktu cadangan:

- Kamera live di laptop: waktu tiap frame diambil dari clock laptop yang sudah dikoreksi NTP.
- Video tanpa kode waktu: aplikasi memakai timestamp video (clock kamera). Hasilnya hanya perkiraan laju, tanpa selisih terhadap NTP.

### 2. Dial dan arah 12

Aplikasi mencari lingkaran dial dengan HoughCircles pada 9 frame, lalu merapatkan tepinya pada citra polar. Arah angka 12 diambil dari 12 indeks jam, dengan anggapan angka 12 kira-kira di atas. Jika model AI terpasang, model yang menemukan dial lebih dulu, termasuk pada putaran berapa pun (lihat [Model AI dan dataset](#model-ai-dan-dataset)). Jika keduanya gagal, posisi dial bisa ditentukan dengan tiga klik di gambar (pusat, tepi, angka 12) atau dengan mengetik angkanya.

### 3. Jarum detik

Setiap frame diubah ke koordinat polar pada pita 0,5 sampai 0,9 radius dial. Jarum detik adalah satu-satunya benda di dial yang bergerak 6 derajat per detik. Aplikasi mengurangi latar yang diam, meluruskan frame mengikuti gerak 6 derajat per detik, lalu membaca sudut jarum dari pusat berat puncaknya. Frame saat jarum detik tertutup jarum lain dibuang.

Sudut diubah menjadi detik yang ditunjukkan jam (`detik_jam = sudut / 6`), lalu dibuat kontinu saat melewati 60 ke 0.

### 4. Regresi satu rekaman

Untuk tiap rekaman, aplikasi mencocokkan `detik_jam = a × t_ref + b` dengan regresi robust (SciPy `least_squares` dengan loss soft L1, lalu titik yang menyimpang lebih dari 5 kali simpangan robust dibuang). Pada rekaman 55 detik atau lebih, regresi juga memuat suku sinus sekali dan dua kali per putaran jarum. Suku itu menyerap galat dari pusat dial yang sedikit meleset dan dari kamera yang miring.

Hasilnya selisih jam terhadap NTP, beserta ketidakpastian, R², amplitudo error, dan grafik residual. Aplikasi juga mengenali jam quartz, yang jarumnya melompat sekali per detik, lalu mengoreksi selisihnya 0,5 detik. Jika posisi jam di video bergeser selama rekaman, aplikasi menampilkan peringatan.

### 5. Laju dari dua sesi

Satu rekaman pendek tidak cukup untuk menghitung laju. Dalam satu menit, jam berlaju +5 s/d hanya bergeser 0,0035 detik. Dalam 6 jam pergeserannya 1,25 detik, dan itu mudah diukur. Karena itu laju dihitung dari dua sesi yang disimpan:

```
laju (s/d) = (selisih sesi 2 - selisih sesi 1) / jarak kedua sesi (hari)
```

Halaman Hasil membandingkan laju beserta ketidakpastian 95% dengan rentang COSC, -4 sampai +6 s/d. Statusnya di dalam rentang, di luar rentang, atau belum dapat dipastikan jika ketidakpastiannya melewati batas rentang.

## Tech stack

| Bagian | Teknologi | Dipakai untuk |
|---|---|---|
| Bahasa | Python 3.12 | seluruh aplikasi dan training |
| Computer vision | OpenCV (`opencv-python-headless`) | membaca video, HoughCircles, citra polar, penanda ArUco, menjalankan model ONNX lewat `cv2.dnn` |
| Numerik | NumPy, SciPy | operasi array dan regresi robust |
| Waktu acuan | ntplib | query server NTP |
| Antarmuka | Streamlit, `streamlit-image-coordinates` | halaman web aplikasi dan klik manual posisi dial |
| Kode waktu di layar | HTML dan JavaScript | menggambar kode waktu 10 kali per detik di browser |
| Grafik | Matplotlib | grafik selisih per frame dan residual |
| Penyimpanan | file JSON | satu file per sesi di `data/sessions/` |
| Test | pytest | test dengan video sintetis, tanpa internet |
| Training AI | Ultralytics YOLO11n-pose, Google Colab (GPU), Roboflow | melatih model keypoint dan mengekspornya ke ONNX |

Paket training (Ultralytics, Roboflow, onnx) tidak ada di `requirements.txt`. Aplikasi hanya membaca file ONNX, jadi tidak memerlukan PyTorch.

## Struktur repo

```
src/
├── app.py              # aplikasi Streamlit (halaman Kode Waktu, Ukur, Hasil)
├── pipeline.py         # alur satu video: waktu acuan, dial, jarum detik, regresi
├── sessions.py         # simpan dan baca sesi (JSON)
├── beacon/             # kode waktu: encode, gambar, baca, halaman HTML
├── capture/            # baca file video dan rekam kamera live
├── reference/          # sumber waktu acuan: NTP, kode waktu, clock kamera, kamera live
├── vision/             # dial, jarum detik, sudut, gerakan kamera, model keypoint
├── analysis/           # regresi, laju dua sesi, status COSC
└── ui/                 # isi tiap halaman dan grafik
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

## Mencoba tanpa jam

Dua video jam sintetis cukup untuk mencoba seluruh alur, dari unggah video sampai laju tampil.

1. Buka terminal kedua di folder proyek, karena terminal pertama dipakai aplikasi. Buat dua video jam yang sama, berlaju +8 s/d, dengan jarak rekaman 6 jam:

   ```powershell
   .venv\Scripts\python tools/synthetic_watch.py --out data/samples/pagi.mp4 --rate 8
   .venv\Scripts\python tools/synthetic_watch.py --out data/samples/siang.mp4 --rate 8 --after-hours 6
   ```

2. Di browser, buka halaman Ukur, pilih Upload video, lalu unggah `data/samples/pagi.mp4`.
3. Periksa pratinjaunya: lingkaran harus mengikuti tepi dial dan garisnya mengarah ke angka 12. Tekan Ukur jam ini.
4. Selisih yang tampil sekitar +9,9 detik. Isi Nama jam, misalnya `sintetis`, lalu tekan Simpan sesi.
5. Ulangi langkah 2 sampai 4 untuk `data/samples/siang.mp4` dengan nama jam yang sama. Selisihnya sekitar +11,9 detik.
6. Buka halaman Hasil dan pilih jam `sintetis`. Laju yang tampil sekitar +8,0 s/d.

## Mengukur jam asli

1. Di laptop yang menjalankan aplikasi, buka halaman Kode Waktu, lalu tekan Layar penuh. Jangan membukanya di perangkat lain, karena koreksi NTP dihitung untuk jam laptop itu. Pola kotak di layar memuat waktu NTP dan berganti 10 kali per detik.
2. Letakkan jam di samping pola itu, dengan angka 12 kira-kira di atas.
3. Pasang HP pada penyangga dan rekam jam beserta polanya selama 1 menit, dengan setelan 1080p 30 fps.
4. Unggah videonya di halaman Ukur. Periksa apakah lingkaran mengikuti tepi dial dan garisnya mengarah ke angka 12, lalu tekan Ukur jam ini.
5. Isi nama jam dan simpan sesi.
6. Ulangi 6 sampai 12 jam kemudian, lalu buka halaman Hasil.

Halaman Ukur juga bisa merekam langsung dari kamera laptop. Pada mode ini laptop mencatat waktu NTP tiap frame, jadi pola di layar tidak diperlukan.

## Memeriksa ketelitian dengan kamera HP

Halaman Kode Waktu bisa menampilkan jam simulasi dengan laju yang Anda tentukan. Rekam layar itu dengan HP, tunggu minimal 30 menit, lalu rekam lagi. Laju di halaman Hasil harus mendekati laju yang Anda isi, dan selisihnya bisa dicocokkan dengan angka di bawah jam simulasi.

## Ketelitian

Pengujian dengan laju yang sudah diketahui:

| Uji | Laju asli | Hasil ukur |
|---|---|---|
| Video sintetis, dua sesi berjarak 6 jam | +5 s/d | +5,0 ± 0,6 s/d |
| Rekaman layar jam simulasi, dua sesi berjarak 17 menit | +240 s/d | +239,6 ± 13,7 s/d |

Ketidakpastian laju (2 sigma) mengecil saat jarak rekaman bertambah:

| Rekaman | Ketidakpastian laju |
|---|---|
| Satu rekaman 1 menit | sekitar ±40 sampai ±50 s/d |
| Dua rekaman berjarak 3 jam | ±1,3 s/d |
| Dua rekaman berjarak 6 jam | ±0,6 s/d |
| Dua rekaman berjarak 12 jam | ±0,3 s/d |

Angka untuk dua rekaman mengasumsikan galat selisih 0,05 detik per rekaman. Asumsi ini masih harus diperiksa dengan kamera HP.

## Batasan

- Jam harus memiliki jarum detik di tengah dial. Jarum detik kecil di sub-dial belum didukung.
- Tanpa model AI, aplikasi hanya membaca jarum detik, jadi selisih yang tampil selalu antara -30 dan +30 detik.
- Tanpa model AI, jarak dua rekaman sebaiknya tidak lebih dari 12 jam. Di atas itu, pergeseran lebih dari 30 detik tidak bisa dibedakan.
- Model AI baru diuji pada 25 foto jam asli, dan kadang menukar jarum. Karena itu selisih lengkap dari model hanya dipakai untuk laju jika dua sesi berjarak lebih dari 12 jam, disertai peringatan.
- Jam mekanikal terbaca 0,05 sampai 0,1 detik lebih lambat karena jarumnya melompat per detak. Nilainya sama di tiap rekaman, jadi lajunya tetap benar.
- Laju jam mekanikal berubah menurut posisi dan sisa tenaga pegas. Simpan jam pada posisi yang sama di antara dua rekaman.
- Jika HP atau jam bergeser selama rekaman, hasilnya bisa salah. Aplikasi menampilkan peringatan saat mendeteksinya.
- Video tanpa kode waktu hanya menghasilkan perkiraan laju menurut jam kamera.

## Menjalankan test

```powershell
.venv\Scripts\python -m pytest -q
```

Test membuat video sintetisnya sendiri dan tidak memakai internet. Prosesnya sekitar 10 menit. Test akurasi memeriksa bahwa laju terukur dari video sintetis +5 s/d meleset kurang dari 1 s/d. Jika file model ada di `models/`, satu test tambahan memeriksa hal yang sama dengan model itu.

## Rencana berikutnya

LED pada ESP32 yang tersinkron NTP akan menggantikan kode waktu di layar, sehingga pengukuran tidak lagi memerlukan laptop di samping jam. Sumber waktu baru cukup mengikuti interface `TimeReference` di `src/reference/base.py`. Tahap setelahnya mencakup ring light, koneksi BLE, dan aplikasi mobile dengan riwayat pengukuran di cloud.
