
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# ==========================================
# KONFIGURASI
# ==========================================

OUTPUT_DIR = Path("outputs")

# Urutan kelas dataset
class_names = [
    "Cecidomyiidae",
    "Chloropidae",
    "Cicadellidae",
    "Crambidae",
    "Curculionidae",
    "Delphacidae",
    "Ephydridae",
    "Hesperiidae",
    "Noctuidae",
    "Phlaeothripidae",
    "Thripidae"
]

# ==========================================
# MEMBACA CONFUSION MATRIX
# ==========================================

cnn_cm = plt.imread(
    OUTPUT_DIR / "cnn_confusion_matrix.png"
)

mobilenet_cm = plt.imread(
    OUTPUT_DIR / "mobilenet_confusion_matrix.png"
)

print("=" * 55)
print("ANALISIS CONFUSION MATRIX")
print("=" * 55)

print("\nFile confusion matrix berhasil ditemukan.")

# ==========================================
# VISUALISASI KEDUA CONFUSION MATRIX
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(22, 9)
)

axes[0].imshow(cnn_cm)
axes[0].set_title("CNN Confusion Matrix")

axes[1].imshow(mobilenet_cm)
axes[1].set_title("MobileNetV2 Confusion Matrix")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison_confusion_matrix.png",
    dpi=300
)

plt.show()
plt.close()

print("\nGrafik perbandingan confusion matrix berhasil disimpan:")
print("outputs/comparison_confusion_matrix.png")
