link web : https://pc-component-identification.streamlit.app/

# Identifikasi Komponen Perangkat Komputer Menggunakan Deep Learning dengan CNN dan MobileNetV2

Aplikasi web berbasis **Deep Learning** untuk mengidentifikasi berbagai jenis komponen perangkat komputer melalui gambar. Proyek ini membandingkan performa dua model, yaitu **Convolutional Neural Network (CNN)** dan **MobileNetV2**, dalam melakukan klasifikasi gambar ke dalam 14 kategori komponen komputer.

## 1. Deskripsi Proyek

Komponen perangkat komputer memiliki bentuk dan karakteristik visual yang berbeda-beda. Namun, proses identifikasi secara manual terkadang membutuhkan pengetahuan khusus mengenai perangkat keras komputer.

Proyek ini bertujuan mengembangkan sistem identifikasi komponen komputer secara otomatis menggunakan teknologi Deep Learning dan pengolahan citra. Pengguna dapat mengunggah gambar komponen komputer melalui aplikasi web, kemudian sistem akan memprediksi kategori komponen tersebut.

Penelitian ini menggunakan dua arsitektur model, yaitu CNN yang dibangun dari awal (*from scratch*) dan MobileNetV2 dengan pendekatan *transfer learning*. Kedua model dievaluasi menggunakan dataset dan data pengujian yang sama untuk mengetahui model dengan performa terbaik.

### Tujuan Pengembangan

- Mengembangkan sistem klasifikasi gambar komponen perangkat komputer.
- Menerapkan metode Deep Learning menggunakan CNN dan MobileNetV2.
- Membandingkan performa kedua model berdasarkan metrik evaluasi.
- Mengimplementasikan model terbaik ke dalam aplikasi web interaktif.
- Menyediakan visualisasi hasil prediksi dan interpretasi menggunakan Grad-CAM.

## 2. Dataset

Dataset yang digunakan adalah **PC Parts Images Dataset Classification** yang diperoleh dari Kaggle.

Sumber dataset:  
https://www.kaggle.com/datasets/asaniczka/pc-parts-images-dataset-classification

Informasi dataset:

| Keterangan | Jumlah |
|---|---:|
| Total gambar | 3.279 |
| Data Training | 2.289 |
| Data Validation | 490 |
| Data Testing | 500 |
| Jumlah kelas | 14 |

### Kategori Komponen

Dataset terdiri dari 14 kategori komponen komputer:

1. Cables
2. Case
3. CPU
4. GPU
5. HDD
6. Headset
7. Keyboard
8. Microphone
9. Monitor
10. Motherboard
11. Mouse
12. RAM
13. Speakers
14. Webcam

## 3. Model Deep Learning

Penelitian ini menggunakan dua model untuk melakukan klasifikasi gambar.

### A. Convolutional Neural Network (CNN)

CNN merupakan arsitektur Deep Learning yang dirancang untuk memproses data berbentuk gambar. Model ini dibangun dari awal (*from scratch*) dengan beberapa lapisan utama, seperti convolution, pooling, batch normalization, dan fully connected layer.

CNN mempelajari pola visual gambar secara mandiri selama proses pelatihan.

### B. MobileNetV2

MobileNetV2 merupakan arsitektur CNN yang menggunakan pendekatan efisien untuk ekstraksi fitur gambar. Pada penelitian ini, MobileNetV2 menggunakan bobot pretrained ImageNet melalui pendekatan *transfer learning*.

Backbone MobileNetV2 digunakan untuk mengekstraksi fitur visual, sedangkan lapisan classifier disesuaikan untuk mengenali 14 kategori komponen komputer.

### Implementasi Aplikasi

Aplikasi web dikembangkan menggunakan Streamlit dengan beberapa fitur:

- **Image Upload:** Mengunggah gambar komponen komputer.
- **Image Preview:** Menampilkan gambar yang akan diidentifikasi.
- **Prediction:** Menghasilkan prediksi kategori komponen.
- **Top 3 Predictions:** Menampilkan tiga prediksi dengan nilai keyakinan tertinggi.
- **Confidence Score:** Menampilkan tingkat keyakinan hasil prediksi.
- **Grad-CAM:** Memvisualisasikan area gambar yang berpengaruh terhadap prediksi model.

## 4. Hasil dan Analisis

Evaluasi dilakukan menggunakan 500 gambar pada data testing. Kedua model menggunakan data pengujian yang sama agar hasil perbandingan lebih objektif.

### Perbandingan Metrik Evaluasi

| Metrik | CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 39,00% | 73,60% |
| Precision | 39,97% | 74,77% |
| Recall | 39,19% | 72,88% |
| F1-Score | 37,41% | 72,76% |

### Visualisasi Perbandingan Model

![Perbandingan Model](results/model_comparison.png)

### Confusion Matrix CNN

![Confusion Matrix CNN](results/cnn_confusion_matrix.png)

### Confusion Matrix MobileNetV2

![Confusion Matrix MobileNetV2](results/mobilenetv2_confusion_matrix.png)

### Analisis Hasil

Berdasarkan hasil pengujian, MobileNetV2 memperoleh performa lebih baik dibandingkan CNN pada seluruh metrik evaluasi. MobileNetV2 menghasilkan accuracy sebesar 73,60%, sedangkan CNN memperoleh 39,00%. Dengan demikian, terdapat peningkatan accuracy sebesar 34,60 poin.

Hasil tersebut menunjukkan bahwa penggunaan pretrained model dengan pendekatan transfer learning memberikan performa lebih baik dibandingkan pelatihan CNN dari awal pada eksperimen ini. Oleh karena itu, MobileNetV2 dipilih sebagai model utama dalam aplikasi identifikasi komponen perangkat komputer.

## 5. Instalasi dan Menjalankan Aplikasi

### Persyaratan

Pastikan perangkat telah memiliki:

- Python 3.12
- pip
- Git

### Langkah Instalasi

**1. Clone repository**

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
```

**2. Masuk ke folder proyek**

```bash
cd pc-component-identification
```

**3. Buat virtual environment**

Windows:

```bash
python -m venv venv
```

**4. Aktifkan virtual environment**

```bash
venv\Scripts\activate
```

**5. Instal dependensi**

```bash
pip install -r requirements.txt
```

**6. Jalankan aplikasi**

```bash
streamlit run app.py
```

Aplikasi dapat diakses melalui browser pada alamat lokal:

```text
http://localhost:8501
```

Pastikan file model dan konfigurasi yang diperlukan tersedia di dalam folder `models`.

## 6. Struktur Repository

```text
pc-component-identification/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── best_mobilenetv2.keras
│   ├── best_cnn.keras
│   └── class_names.json
│
├── results/
│   ├── model_comparison.png
│   ├── cnn_confusion_matrix.png
│   ├── mobilenetv2_confusion_matrix.png
│   └── model_comparison.csv
│
└── assets/
```

## 7. Live Demo

Aplikasi identifikasi komponen perangkat komputer dapat diakses melalui tautan berikut:

**Streamlit Community Cloud:**  
[Tambahkan URL aplikasi setelah deployment berhasil]

**GitHub Repository:**  
[Tambahkan URL repository GitHub]

---

## 8. Teknologi yang Digunakan

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pandas
- OpenCV
- Pillow
- Matplotlib

## 9. Kesimpulan

Berdasarkan eksperimen yang dilakukan, MobileNetV2 memberikan hasil klasifikasi yang lebih baik dibandingkan CNN yang dibangun dari awal. Penggunaan pendekatan transfer learning membantu meningkatkan kemampuan model dalam mengenali berbagai kategori komponen perangkat komputer pada dataset yang digunakan.

Model MobileNetV2 kemudian diimplementasikan ke dalam aplikasi web berbasis Streamlit yang dilengkapi dengan fitur prediksi, Top 3 Predictions, Confidence Score, dan visualisasi Grad-CAM.

Proyek ini diharapkan dapat menjadi salah satu penerapan Deep Learning dalam membantu proses identifikasi komponen perangkat komputer secara otomatis.

---

**Project:** Identifikasi Komponen Perangkat Komputer Menggunakan Deep Learning  
**Framework:** TensorFlow & Streamlit  
**Model Utama:** MobileNetV2  
**Dataset:** PC Parts Images Dataset Classification
