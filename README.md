# 🌾 Rice Pest Classification – UAP-Farm

**Sistem Klasifikasi Hama Padi Berbasis Deep Learning Menggunakan CNN dan MobileNetV2**

[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit)](https://uap-farm-rice-pest-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)](https://www.tensorflow.org/)

## 📌 1. Deskripsi Project

Rice Pest Classification merupakan aplikasi berbasis Artificial Intelligence (AI) dan Deep Learning yang dikembangkan untuk mengidentifikasi jenis hama pada tanaman padi melalui gambar.

Project ini menggunakan dua arsitektur Deep Learning, yaitu **Convolutional Neural Network (CNN)** dan **MobileNetV2**. Kedua model dilatih dan dievaluasi untuk membandingkan kemampuan klasifikasi gambar hama padi.

Aplikasi dikembangkan menggunakan Streamlit sehingga pengguna dapat mengunggah gambar, memperoleh hasil prediksi, melihat tingkat confidence, serta mengeksplorasi hasil evaluasi model.

## 🎯 2. Tujuan Project

1. Mengembangkan sistem klasifikasi gambar hama padi berbasis Deep Learning.
2. Mengimplementasikan dan membandingkan model CNN dan MobileNetV2.
3. Menganalisis performa model menggunakan metrik evaluasi.
4. Mengembangkan visualisasi hasil training dan evaluasi.
5. Mengimplementasikan Grad-CAM untuk membantu memahami area gambar yang diperhatikan model.
6. Membangun aplikasi web interaktif untuk melakukan prediksi hama padi.

## 📂 3. Dataset

Dataset yang digunakan adalah **RP11 (Rice Pest Dataset)** yang berfokus pada klasifikasi hama padi.

Informasi dataset:

| Keterangan | Jumlah |
|---|---:|
| Gambar asli | 4.559 |
| Jumlah kelas | 11 |
| Training | 3.647 |
| Validation | 455 |
| Testing | 457 |
| Objek hasil preprocessing | 7.168 |

**Catatan:** Jumlah 7.168 merupakan objek hasil preprocessing, bukan jumlah gambar asli.

### Kategori Hama

Dataset terdiri dari 11 kelas:

1. Cecidomyiidae
2. Chloropidae
3. Cicadellidae
4. Crambidae
5. Curculionidae
6. Delphacidae
7. Ephydridae
8. Hesperiidae
9. Noctuidae
10. Phlaeothripidae
11. Thripidae

### Preprocessing Dataset

Tahapan preprocessing meliputi:

- Pemeriksaan struktur dataset.
- Pembacaan anotasi gambar.
- Pemrosesan gambar berdasarkan anotasi objek.
- Pengelompokan data training, validation, dan testing.
- Penyesuaian ukuran gambar menjadi 224 × 224 piksel.
- Persiapan data untuk proses training model.

## 🧠 4. Model Deep Learning

Project ini menggunakan dua model utama.

### A. Convolutional Neural Network (CNN)

CNN digunakan sebagai model pembanding untuk melakukan klasifikasi gambar hama padi. Arsitektur ini memanfaatkan operasi convolution dan pooling untuk mengekstraksi fitur gambar sebelum proses klasifikasi.

### B. MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang dirancang agar efisien dalam pemrosesan gambar. Model ini menggunakan pendekatan transfer learning dengan memanfaatkan bobot pretrained ImageNet dan menyesuaikan lapisan klasifikasi untuk 11 kelas hama padi.

## 📊 5. Hasil Evaluasi Model

Berdasarkan hasil pengujian pada data testing, diperoleh hasil berikut:

| Model | Test Accuracy |
|---|---:|
| CNN | 16,29% |
| MobileNetV2 | 73,88% |

MobileNetV2 memperoleh akurasi lebih tinggi dibandingkan CNN dengan selisih 57,59 poin persentase.

Hasil tersebut menunjukkan bahwa MobileNetV2 memberikan performa klasifikasi yang lebih baik pada eksperimen ini.

### Visualisasi Evaluasi

Visualisasi yang disediakan dalam project meliputi:

- Perbandingan accuracy.
- Perbandingan loss.
- Perbandingan test accuracy.
- Confusion matrix.
- Distribusi dataset.

Grafik evaluasi dapat ditemukan pada folder `outputs/`.

## 🔍 6. Explainable AI – Grad-CAM

Project ini juga mengimplementasikan **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

Grad-CAM digunakan untuk menghasilkan visualisasi area gambar yang berkontribusi terhadap prediksi model.

Fitur ini menampilkan:

- Gambar asli.
- Heatmap.
- Overlay heatmap pada gambar asli.

Visualisasi tersebut membantu pengguna memahami bagian gambar yang menjadi perhatian model saat melakukan klasifikasi.

Grad-CAM merupakan alat interpretasi model, bukan jaminan bahwa prediksi selalu benar.

## 🌐 7. Fitur Aplikasi Web

Aplikasi dikembangkan menggunakan Streamlit dengan tampilan dark green dan desain interaktif.

Fitur utama:

| Fitur | Deskripsi |
|---|---|
| Dashboard | Menampilkan informasi project dan ringkasan model |
| Prediksi Hama | Mengidentifikasi gambar hama padi |
| Prediksi Gambar Umum | Melakukan klasifikasi gambar menggunakan model ImageNet |
| Evaluasi Model | Menampilkan hasil evaluasi CNN dan MobileNetV2 |
| Visualisasi | Menampilkan grafik accuracy, loss, dan confusion matrix |
| Dataset Explorer | Mengeksplorasi informasi dataset |
| Grad-CAM | Memvisualisasikan area yang diperhatikan model |

## 🚀 8. Deployment

Aplikasi dapat diakses melalui Streamlit Cloud:

**Live Demo:**

https://uap-farm-rice-pest-ai.streamlit.app/

**GitHub Repository:**

https://github.com/Khoirunnisaah18/UAP-Farm

## 💻 9. Instalasi dan Menjalankan Project

### Persyaratan

- Python
- PDM (opsional, jika menggunakan konfigurasi project PDM)
- Git

### Langkah 1 – Clone Repository

```bash
git clone https://github.com/Khoirunnisaah18/UAP-Farm.git
```

### Langkah 2 – Masuk ke Folder Project

```bash
cd UAP-Farm
```

### Langkah 3 – Instalasi Dependencies

Jika menggunakan PDM:

```bash
pdm install
```

Pastikan dependensi berikut tersedia:

- streamlit
- tensorflow
- numpy
- pandas
- Pillow
- matplotlib
- scikit-learn
- seaborn
- opencv-python-headless

### Langkah 4 – Menjalankan Aplikasi

```bash
pdm run streamlit run app.py
```

Atau menggunakan Streamlit secara langsung:

```bash
streamlit run app.py
```

## 📁 10. Struktur Project

```text
UAP-Farm/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── cnn_rice_pest.keras
│   └── mobilenetv2_rice_pest.keras
│
├── outputs/
│   ├── comparison_accuracy.png
│   ├── comparison_loss.png
│   ├── comparison_test_accuracy.png
│   └── confusion_matrix/
│
├── src/
│   ├── predict.py
│   ├── predict_general.py
│   ├── gradcam.py
│   └── ...
│
├── requirements.txt
├── pyproject.toml
├── pdm.lock
├── .gitignore
└── README.md
```

*Struktur di atas merupakan gambaran komponen utama project. Beberapa subfolder dapat berbeda mengikuti implementasi aktual.*

## ⚠️ 11. Keterbatasan Model

Beberapa keterbatasan dalam project ini:

1. Performa model CNN masih rendah dibandingkan MobileNetV2.
2. Hasil prediksi dipengaruhi kualitas dan karakteristik gambar yang diunggah.
3. Confidence merupakan probabilitas keluaran model dan bukan jaminan kebenaran prediksi.
4. Model hanya dirancang untuk mengenali 11 kelas yang tersedia pada dataset.
5. Performa model masih dapat ditingkatkan melalui tuning hyperparameter, augmentasi data, dan fine-tuning.

## 🔮 12. Pengembangan Selanjutnya

Pengembangan yang dapat dilakukan antara lain:

- Meningkatkan akurasi model CNN.
- Melakukan fine-tuning MobileNetV2.
- Menambahkan model klasifikasi lainnya.
- Mengoptimalkan preprocessing gambar.
- Menambahkan fitur interpretasi model.
- Mengembangkan aplikasi agar lebih responsif dan mudah digunakan.

## 👩‍💻 13. Pengembang

**Project:** Rice Pest Classification – UAP-Farm

**Bidang:** Artificial Intelligence, Deep Learning, Computer Vision

**Teknologi:** Python, TensorFlow, Keras, Streamlit, OpenCV, MobileNetV2, CNN.

---

*Project ini dikembangkan sebagai bagian dari penyelesaian tugas akademik dengan fokus pada penerapan Deep Learning untuk klasifikasi hama tanaman padi.*
