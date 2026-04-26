# 🎭 Emotion Detection CNN System (Production-Ready)

Sebuah sistem cerdas deteksi emosi wajah *real-time* berbasis **Convolutional Neural Networks (CNN)** dan **Google MediaPipe**, dirancang dengan standar arsitektur *software engineer* profesional.

---

## ✨ Fitur Unggulan

- **🚀 Super Fast Face Detection**: Menggunakan **MediaPipe Tasks API** yang jauh lebih cepat, stabil, dan tahan terhadap rotasi wajah dibandingkan metode usang *Haar Cascade*.
- **🧠 Advanced AI Model**: Dilatih menggunakan dataset masif (43.600+ gambar gabungan FER2013 & MMAFEDB) yang diseimbangkan (maks 5.000 gambar per kelas) untuk akurasi tinggi dan tanpa bias kelas "Neutral".
- **⚡ In-Memory Processing**: Arsitektur prediksi data berkecepatan tinggi yang memproses matriks wajah (*Numpy Arrays*) sepenuhnya di **RAM**, tanpa menumpuk sampah gambar sementara di *hard disk* (0 I/O Bottleneck).
- **📊 Modern Architecture**: Struktur *folder* modular yang bersih dan terpisah antara logika *Core AI*, *API*, *CLI*, dan *Web Dashboard*.

---

## 📁 Struktur Direktori Proyek

Proyek ini menggunakan standar struktur *Production-Grade*:

```text
emotion-cnn/
├── 📁 api/           # Endpoint FastAPI (Jika dibutuhkan untuk integrasi external)
├── 📁 cli/           # Tools Command Line untuk deteksi real-time via Terminal
│   └── webcam_fast.py # Program utama kamera super cepat
├── 📁 configs/       # Manajemen konfigurasi terpusat (settings.py, yaml)
├── 📁 core/          # Otak utama AI
│   ├── robust_detection.py # Modul integrasi Google MediaPipe
│   └── utils.py      # Preprocessing gambar & prediksi berbasis RAM
├── 📁 logs/          # Tempat menyimpan file output latihan dan log sistem
├── 📁 model/         # Tempat penyimpanan model AI (.h5 / .tflite) yang sudah dilatih
├── 📁 scripts/       # Script esensial untuk melatih AI dan memanipulasi dataset
│   ├── merge_dataset.py  # Penggabung & penyeimbang ribuan gambar
│   └── train_balanced.py # Script utama pelatihan CNN dengan Early Stopping
├── 📁 tests/         # Unit testing untuk mengecek kesehatan sistem
├── 📁 web/           # Kode antarmuka Web Dashboard interaktif (Streamlit)
│   └── app.py
└── 📄 requirements.txt # Daftar dependensi (TensorFlow >=2.20.0, MediaPipe, dll)
```

---

## 🛠️ Persiapan Lingkungan (Quick Start)

### 1. Instalasi Dependensi
Pastikan Anda menggunakan Python Virtual Environment (`venv`):
```powershell
# Aktifkan virtual environment
.\venv\Scripts\activate

# Install semua paket yang dibutuhkan
pip install -r requirements.txt
```

### 2. Mempersiapkan Dataset (Otomatis)
Sistem ini menggunakan penggabung dataset otomatis yang akan membatasi gambar maksimal 5.000 per emosi agar AI tidak menjadi bias.
```powershell
python scripts\merge_dataset.py
```
*Catatan: Dataset hasil gabungan secara otomatis diekstrak di luar OneDrive (ke `C:\Users\niluh\dataset_merged`) untuk mengatasi limitasi I/O OneDrive Windows.*

---

## 🧠 Cara Melatih Ulang Model AI

Jika Anda ingin membuat AI ini lebih cerdas dengan gambar baru, jalankan perintah latihan. Script ini sudah dilengkapi proteksi `Early Stopping` (AI akan berhenti otomatis jika sudah mencapai kecerdasan mentoknya):

```powershell
# Perbaiki isu encoding terminal sebelum melatih
$env:PYTHONIOENCODING="utf-8"

# Jalankan pelatihan
python scripts\train_balanced.py
```

Model terbaik akan disimpan secara otomatis ke folder `model/` dengan nama seperti `balanced_cnn_1777188136.h5`. Akurasi rata-rata yang dicapai model ini adalah **~62%+** pada arsitektur CNN klasik.

---

## 📸 Menjalankan Kamera Pendeteksi (Real-Time)

Untuk menguji kecerdasan AI Anda secara seketika melalui kamera *webcam*:

```powershell
python cli\webcam_fast.py --model model/nama_model_terbaru_anda.h5
```
Tekan tombol **'q'** pada keyboard Anda untuk mematikan kamera.

---

## 🌐 Menjalankan Web Dashboard (Streamlit)

Proyek ini dilengkapi *dashboard* antarmuka cantik yang berjalan sepenuhnya secara lokal (*localhost*) tanpa perlu *hosting* pihak ketiga.

```powershell
streamlit run web\app.py
```

---
*Dibuat dan dirawat secara profesional untuk standar kecerdasan buatan tingkat lanjut.*