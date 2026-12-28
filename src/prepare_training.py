
from pathlib import Path
import json

# Lokasi dataset
DATA_DIR = Path("data/processed/rice_pest_classification")
TRAIN_DIR = DATA_DIR / "train"

# Mengambil nama kelas
class_names = sorted([
    folder.name
    for folder in TRAIN_DIR.iterdir()
    if folder.is_dir()
])

# Menghitung jumlah gambar setiap kelas
class_counts = {}

for class_name in class_names:
    class_dir = TRAIN_DIR / class_name
    total = len(list(class_dir.glob("*.jpg")))
    class_counts[class_name] = total

# Menghitung class weight
total_samples = sum(class_counts.values())
num_classes = len(class_names)

class_weights = {}

for index, class_name in enumerate(class_names):
    weight = total_samples / (
        num_classes * class_counts[class_name]
    )

    class_weights[index] = round(weight, 4)

# Menyimpan pemetaan kelas dan bobot
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

result = {
    "class_names": class_names,
    "class_counts": class_counts,
    "class_weights": class_weights
}

with open(output_dir / "class_weights.json", "w") as file:
    json.dump(result, file, indent=4)

# Menampilkan hasil
print("=" * 55)
print("HASIL PERHITUNGAN CLASS WEIGHT")
print("=" * 55)

for index, class_name in enumerate(class_names):
    print(
        f"{class_name:20s} "
        f"Jumlah: {class_counts[class_name]:5d} "
        f"Weight: {class_weights[index]}"
    )

print("\nTotal data:", total_samples)
print("Jumlah kelas:", num_classes)
print("File tersimpan: outputs/class_weights.json")
