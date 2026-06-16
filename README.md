# 🥾 ShoeAI — CNN Klasifikasi Alas Kaki

**Implementasi CNN untuk Klasifikasi Shoe, Sandal, dan Boot Berbasis Web Menggunakan Flask**

---

## 📌 Deskripsi

Aplikasi web berbasis **Flask** yang menggunakan model **Convolutional Neural Network (CNN)** dengan **TensorFlow/Keras** untuk mengklasifikasikan gambar alas kaki ke dalam tiga kategori:

- 🥾 **Boot**
- 🩴 **Sandal**
- 👟 **Shoe**

---

## 🗂️ Struktur Project

```
shoe-classifier/
├── app.py                  # Flask app utama
├── train_model.py          # Script training CNN
├── requirements.txt
├── Procfile                # Gunicorn entry point
├── runtime.txt             # Python 3.11
├── railway.json            # Railway deploy config
├── .gitignore
│
├── utils/
│   ├── __init__.py
│   └── predict.py          # Preprocessing & inference
│
├── model/
│   └── shoe_classifier.keras   # (dihasilkan setelah training)
│
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── about.html
│   ├── predict.html
│   ├── result.html
│   ├── 404.html
│   └── 500.html
│
└── static/
    ├── css/style.css
    ├── js/main.js
    ├── uploads/            # Gambar yang diupload user
    └── plots/              # Grafik training (accuracy, loss, CM)
```

---

## 🚀 Cara Menjalankan Lokal

### 1. Clone & Install Dependencies

```bash
git clone <repo-url>
cd shoe-classifier
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Siapkan Kaggle API Key

Letakkan file `kaggle.json` di `~/.kaggle/kaggle.json`:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Train Model

```bash
python train_model.py
```

Model akan disimpan ke `model/shoe_classifier.keras`.
Grafik training disimpan ke `static/plots/`.

### 4. Jalankan Aplikasi

```bash
# Development
python app.py

# Production (Gunicorn)
gunicorn app:app --bind 0.0.0.0:5000 --workers 2 --timeout 120
```

Buka browser: `http://localhost:5000`

---

## ☁️ Deploy ke Railway

1. Push project ke GitHub
2. Buat project baru di [railway.app](https://railway.app)
3. Connect ke repository GitHub
4. Set environment variables di Railway:
   - `SECRET_KEY` = (random string panjang)
5. Railway otomatis mendeteksi `railway.json` dan `Procfile`
6. **Penting:** Upload model `shoe_classifier.keras` ke folder `model/` atau gunakan Railway Volume

> **Catatan:** File model (.keras) berukuran besar — gunakan Git LFS atau upload langsung via Railway CLI / Volume.

---

## 🏗️ Arsitektur Model CNN

```
Input (224×224×3)
    ↓
Conv2D(32) + BatchNorm + MaxPool
    ↓
Conv2D(64) + BatchNorm + MaxPool
    ↓
Conv2D(128) + BatchNorm + MaxPool
    ↓
Flatten
    ↓
Dense(128) + Dropout(0.5)
    ↓
Dense(3, Softmax) → Boot | Sandal | Shoe
```

### Training Config

| Parameter      | Value               |
|---------------|---------------------|
| Input Size     | 224 × 224           |
| Batch Size     | 32                  |
| Max Epochs     | 20                  |
| Optimizer      | Adam (lr=0.001)     |
| Loss           | Categorical CE      |
| EarlyStopping  | patience=5          |
| ModelCheckpoint| val_accuracy        |
| ReduceLROnPlateau | patience=3       |

---

## 🛠️ Tech Stack

| Komponen  | Teknologi              |
|-----------|------------------------|
| Backend   | Flask 3.0              |
| ML        | TensorFlow 2.16 / Keras|
| Frontend  | Bootstrap 5            |
| Server    | Gunicorn               |
| Platform  | Railway                |
| Python    | 3.11                   |

---

## 📊 Dataset

**hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images**

- ~15.000 gambar total
- 3 kelas: Boot, Sandal, Shoe
- Split: 80% train / 20% validation

---

## 📄 Lisensi

MIT License
