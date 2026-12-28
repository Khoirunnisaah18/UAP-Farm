
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# KONFIGURASI
# ==========================================

DATA_DIR = Path("data/processed/rice_pest_classification")
MODEL_PATH = Path("models/cnn_rice_pest.keras")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# ==========================================
# MEMUAT NAMA KELAS
# ==========================================

with open(OUTPUT_DIR / "class_weights.json", "r") as file:
    data = json.load(file)

class_names = data["class_names"]

# ==========================================
# MEMUAT DATA TEST
# ==========================================

print("Memuat dataset test...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=False
)

# ==========================================
# MEMUAT MODEL
# ==========================================

print("Memuat model CNN...")

model = tf.keras.models.load_model(MODEL_PATH)

# ==========================================
# PREDIKSI
# ==========================================

print("Melakukan prediksi...")

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# ==========================================
# EVALUASI
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

print("\n" + "=" * 55)
print("HASIL EVALUASI MODEL CNN")
print("=" * 55)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)

# Simpan laporan
with open(OUTPUT_DIR / "cnn_classification_report.txt", "w") as file:
    file.write(report)

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix - CNN")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cnn_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nEvaluasi CNN selesai.")
print("Laporan: outputs/cnn_classification_report.txt")
print("Confusion matrix: outputs/cnn_confusion_matrix.png")
