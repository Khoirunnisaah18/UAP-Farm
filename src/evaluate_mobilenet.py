
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# KONFIGURASI
# ==========================================

DATA_DIR = Path("data/processed/rice_pest_classification")
MODEL_PATH = Path("models/mobilenetv2_rice_pest.keras")
OUTPUT_DIR = Path("outputs")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

OUTPUT_DIR.mkdir(exist_ok=True)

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

print("\nMemuat model MobileNetV2...")

model = tf.keras.models.load_model(MODEL_PATH)

# ==========================================
# PREDIKSI
# ==========================================

print("\nMelakukan prediksi...")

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

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_text = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print("\n" + "=" * 55)
print("HASIL EVALUASI MOBILENETV2")
print("=" * 55)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(report_text)

# Simpan laporan
with open(
    OUTPUT_DIR / "mobilenet_classification_report.txt",
    "w"
) as file:
    file.write(report_text)

# Simpan metrik dalam JSON
metrics = {
    "accuracy": float(accuracy),
    "macro_precision": report_dict["macro avg"]["precision"],
    "macro_recall": report_dict["macro avg"]["recall"],
    "macro_f1": report_dict["macro avg"]["f1-score"],
    "weighted_f1": report_dict["weighted avg"]["f1-score"]
}

with open(
    OUTPUT_DIR / "mobilenet_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(cm, cmap="Blues")
fig.colorbar(image, ax=ax)

ax.set_title("Confusion Matrix - MobileNetV2")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))

ax.set_xticklabels(
    class_names,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(class_names)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=8
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mobilenet_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEvaluasi MobileNetV2 selesai.")
print("Laporan: outputs/mobilenet_classification_report.txt")
print("Metrik: outputs/mobilenet_metrics.json")
print("Confusion matrix: outputs/mobilenet_confusion_matrix.png")
