from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Lokasi dataset hasil preprocessing
DATA_DIR = Path("data/processed/rice_pest_classification")

splits = ["train", "val", "test"]
data = []

for split in splits:
    split_dir = DATA_DIR / split

    for class_dir in sorted(split_dir.iterdir()):
        if class_dir.is_dir():
            jumlah = len(list(class_dir.glob("*.jpg")))

            data.append({
                "Split": split,
                "Kelas": class_dir.name,
                "Jumlah": jumlah
            })

df = pd.DataFrame(data)

print("\nDISTRIBUSI DATASET HASIL PREPROCESSING")
print("=" * 50)
print(df.to_string(index=False))

# Visualisasi distribusi kelas
pivot_df = df.pivot(
    index="Kelas",
    columns="Split",
    values="Jumlah"
).fillna(0)

ax = pivot_df.plot(
    kind="bar",
    figsize=(14, 7),
    width=0.8
)

plt.title("Distribusi Dataset RP11 Setelah Preprocessing")
plt.xlabel("Kelas Hama")
plt.ylabel("Jumlah Gambar")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Dataset")
plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()

# Simpan hasil
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "distribusi_dataset.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nVisualisasi tersimpan di outputs/distribusi_dataset.png")