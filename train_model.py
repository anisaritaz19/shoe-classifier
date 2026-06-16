"""
train_model.py
==============
Script pelatihan CNN untuk klasifikasi Shoe, Sandal, dan Boot.

Cara penggunaan:
    python train_model.py

Dataset akan diunduh otomatis menggunakan kagglehub.
Model disimpan ke model/shoe_classifier.keras
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ──────────────────────────────────────────────
# KONFIGURASI
# ──────────────────────────────────────────────
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 20
NUM_CLASSES   = 3
CLASS_NAMES   = ['Boot', 'Sandal', 'Shoe']
MODEL_DIR     = 'model'
MODEL_PATH    = os.path.join(MODEL_DIR, 'shoe_classifier.keras')
PLOT_DIR      = os.path.join('static', 'plots')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. DOWNLOAD DATASET
# ──────────────────────────────────────────────
def download_dataset() -> str:
    print("=" * 60)
    print("Mengunduh dataset dari Kaggle …")
    print("=" * 60)
    path = kagglehub.dataset_download(
        "hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images"
    )
    print(f"Dataset tersimpan di: {path}")
    return path


def find_dataset_root(base_path: str) -> str:
    """
    Cari direktori yang berisi sub-folder Boot / Sandal / Shoe.
    """
    for root, dirs, _ in os.walk(base_path):
        normalized = {d.lower() for d in dirs}
        if {'boot', 'sandal', 'shoe'}.issubset(normalized):
            return root
    raise FileNotFoundError(
        f"Tidak dapat menemukan direktori dataset dengan sub-folder Boot/Sandal/Shoe di: {base_path}"
    )


# ──────────────────────────────────────────────
# 2. DATA GENERATOR
# ──────────────────────────────────────────────
def build_generators(dataset_root: str):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.2,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        dataset_root,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42,
        classes=CLASS_NAMES,
    )

    val_gen = val_datagen.flow_from_directory(
        dataset_root,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42,
        classes=CLASS_NAMES,
    )

    print(f"\nTotal training samples  : {train_gen.samples}")
    print(f"Total validation samples: {val_gen.samples}")
    print(f"Class indices           : {train_gen.class_indices}")

    return train_gen, val_gen


# ──────────────────────────────────────────────
# 3. ARSITEKTUR CNN
# ──────────────────────────────────────────────
def build_model() -> tf.keras.Model:
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(*IMG_SIZE, 3)),

        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classifier head
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax'),
    ], name='ShoeClassifierCNN')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    model.summary()
    return model


# ──────────────────────────────────────────────
# 4. CALLBACKS
# ──────────────────────────────────────────────
def build_callbacks():
    return [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ──────────────────────────────────────────────
# 5. PLOT TRAINING HISTORY
# ──────────────────────────────────────────────
def plot_history(history):
    epochs_range = range(1, len(history.history['accuracy']) + 1)

    # Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history['accuracy'],     label='Train Accuracy', marker='o')
    plt.plot(epochs_range, history.history['val_accuracy'], label='Val Accuracy',   marker='s')
    plt.title('Akurasi Model per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'accuracy.png'), dpi=150)
    plt.close()
    print("Grafik akurasi disimpan.")

    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history['loss'],     label='Train Loss', marker='o')
    plt.plot(epochs_range, history.history['val_loss'], label='Val Loss',   marker='s')
    plt.title('Loss Model per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'loss.png'), dpi=150)
    plt.close()
    print("Grafik loss disimpan.")


# ──────────────────────────────────────────────
# 6. EVALUASI
# ──────────────────────────────────────────────
def evaluate_model(model: tf.keras.Model, val_gen):
    print("\n" + "=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)

    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    # Classification report
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print("\nClassification Report:")
    print(report)

    with open(os.path.join(MODEL_DIR, 'classification_report.txt'), 'w') as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("Confusion matrix disimpan.")

    # Simpan ringkasan metrik ke JSON
    loss, acc = model.evaluate(val_gen, verbose=0)
    metrics = {'val_loss': round(float(loss), 4), 'val_accuracy': round(float(acc), 4)}
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nValidation Loss    : {metrics['val_loss']}")
    print(f"Validation Accuracy: {metrics['val_accuracy']}")


# ──────────────────────────────────────────────
# 7. MAIN
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("CNN SHOE CLASSIFIER — TRAINING SCRIPT")
    print("=" * 60)

    # Download dataset
    base_path = download_dataset()
    dataset_root = find_dataset_root(base_path)
    print(f"Dataset root ditemukan: {dataset_root}")

    # Build data generators
    train_gen, val_gen = build_generators(dataset_root)

    # Build model
    model = build_model()

    # Train
    print("\n" + "=" * 60)
    print("MEMULAI TRAINING …")
    print("=" * 60)
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=build_callbacks(),
        verbose=1,
    )

    # Plot history
    plot_history(history)

    # Evaluate
    evaluate_model(model, val_gen)

    print("\n" + "=" * 60)
    print(f"Training selesai! Model disimpan ke: {MODEL_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()
