
from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# KONFIGURASI
# ==========================================

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# MEMBACA HISTORY
# ==========================================

def load_history(file_path):
    with open(file_path, "r") as file:
        history = json.load(file)

    # Mendukung format history Keras maupun
    # format dictionary sederhana.
    if "history" in history:
        history = history["history"]

    return history


cnn_history = load_history(
    OUTPUT_DIR / "cnn_history.json"
)

mobilenet_history = load_history(
    OUTPUT_DIR / "mobilenet_history.json"
)


def get_metric(history, possible_keys):
    for key in possible_keys:
        if key in history:
            return history[key]

    raise KeyError(
        f"Metrik tidak ditemukan. "
        f"Key tersedia: {list(history.keys())}"
    )


cnn_acc = get_metric(
    cnn_history, ["accuracy", "train_accuracy"]
)
cnn_val_acc = get_metric(
    cnn_history, ["val_accuracy", "validation_accuracy"]
)

cnn_loss = get_metric(
    cnn_history, ["loss", "train_loss"]
)
cnn_val_loss = get_metric(
    cnn_history, ["val_loss", "validation_loss"]
)

mobile_acc = get_metric(
    mobilenet_history, ["accuracy", "train_accuracy"]
)
mobile_val_acc = get_metric(
    mobilenet_history, ["val_accuracy", "validation_accuracy"]
)

mobile_loss = get_metric(
    mobilenet_history, ["loss", "train_loss"]
)
mobile_val_loss = get_metric(
    mobilenet_history, ["val_loss", "validation_loss"]
)

# ==========================================
# GRAFIK 1: ACCURACY
# ==========================================

plt.figure(figsize=(11, 6))

plt.plot(
    cnn_acc,
    label="CNN Training Accuracy",
    linewidth=2
)

plt.plot(
    cnn_val_acc,
    label="CNN Validation Accuracy",
    linestyle="--",
    linewidth=2
)

plt.plot(
    mobile_acc,
    label="MobileNetV2 Training Accuracy",
    linewidth=2
)

plt.plot(
    mobile_val_acc,
    label="MobileNetV2 Validation Accuracy",
    linestyle="--",
    linewidth=2
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison_accuracy.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# GRAFIK 2: LOSS
# ==========================================

plt.figure(figsize=(11, 6))

plt.plot(
    cnn_loss,
    label="CNN Training Loss",
    linewidth=2
)

plt.plot(
    cnn_val_loss,
    label="CNN Validation Loss",
    linestyle="--",
    linewidth=2
)

plt.plot(
    mobile_loss,
    label="MobileNetV2 Training Loss",
    linewidth=2
)

plt.plot(
    mobile_val_loss,
    label="MobileNetV2 Validation Loss",
    linestyle="--",
    linewidth=2
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison_loss.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# MEMBACA TEST ACCURACY
# ==========================================

def read_accuracy_from_report(file_path):
    with open(file_path, "r") as file:
        report = file.read()

    match = re.search(
        r"accuracy\s+([\d.]+)",
        report
    )

    if not match:
        raise ValueError(
            f"Accuracy tidak ditemukan dalam {file_path}"
        )

    return float(match.group(1))


cnn_test_accuracy = read_accuracy_from_report(
    OUTPUT_DIR / "cnn_classification_report.txt"
)

with open(
    OUTPUT_DIR / "mobilenet_metrics.json",
    "r"
) as file:
    mobile_metrics = json.load(file)

mobile_test_accuracy = mobile_metrics["accuracy"]

# ==========================================
# GRAFIK 3: PERBANDINGAN TEST ACCURACY
# ==========================================

models = ["CNN", "MobileNetV2"]

accuracies = [
    cnn_test_accuracy * 100,
    mobile_test_accuracy * 100
]

plt.figure(figsize=(8, 6))

bars = plt.bar(
    models,
    accuracies,
    width=0.5
)

plt.title("Perbandingan Test Accuracy")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for bar, value in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{value:.2f}%",
        ha="center",
        fontsize=11
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comparison_test_accuracy.png",
    dpi=300
)

plt.show()
plt.close()

# ==========================================
# SELESAI
# ==========================================

print("\n" + "=" * 55)
print("VISUALISASI TRAINING SELESAI")
print("=" * 55)

print(f"CNN Test Accuracy: {cnn_test_accuracy * 100:.2f}%")
print(
    f"MobileNetV2 Test Accuracy: "
    f"{mobile_test_accuracy * 100:.2f}%"
)

print("\nGrafik berhasil disimpan:")
print("- outputs/comparison_accuracy.png")
print("- outputs/comparison_loss.png")
print("- outputs/comparison_test_accuracy.png")
