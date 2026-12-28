
from pathlib import Path
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path("data/raw/DatasetRP11/RP11/RP11/images")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ==========================================
# ANALISIS RESOLUSI GAMBAR
# ==========================================

def analyze_resolution():

    print("=" * 55)
    print("ANALISIS RESOLUSI DATASET RP11")
    print("=" * 55)

    records = []

    for image_path in BASE_DIR.rglob("*"):

        if (
            not image_path.is_file()
            or image_path.suffix.lower() not in IMAGE_EXTENSIONS
        ):
            continue

        try:
            with Image.open(image_path) as image:

                width, height = image.size

                records.append({
                    "filename": image_path.name,
                    "split": image_path.parent.name,
                    "width": width,
                    "height": height,
                    "resolution": width * height,
                    "format": image.format
                })

        except Exception as error:
            print(f"Gagal membaca {image_path.name}: {error}")

    if not records:
        print("Tidak ada gambar yang berhasil dibaca.")
        return

    df = pd.DataFrame(records)

    # ======================================
    # STATISTIK RESOLUSI
    # ======================================

    print("\nSTATISTIK RESOLUSI GAMBAR")

    print(f"Total gambar : {len(df)}")

    print(
        f"Lebar minimum : {df['width'].min()} piksel"
    )

    print(
        f"Lebar maksimum : {df['width'].max()} piksel"
    )

    print(
        f"Rata-rata lebar : {df['width'].mean():.2f} piksel"
    )

    print(
        f"Tinggi minimum : {df['height'].min()} piksel"
    )

    print(
        f"Tinggi maksimum : {df['height'].max()} piksel"
    )

    print(
        f"Rata-rata tinggi : {df['height'].mean():.2f} piksel"
    )

    print("\nFORMAT GAMBAR")

    print(df["format"].value_counts())

    # ======================================
    # STATISTIK BERDASARKAN SPLIT
    # ======================================

    print("\nRATA-RATA RESOLUSI BERDASARKAN SPLIT")

    print(
        df.groupby("split")[["width", "height"]]
        .mean()
        .round(2)
    )

    # ======================================
    # VISUALISASI DISTRIBUSI RESOLUSI
    # ======================================

    plt.figure(figsize=(10, 6))

    plt.scatter(
        df["width"],
        df["height"],
        alpha=0.4
    )

    plt.title(
        "Distribusi Ukuran Gambar Dataset RP11"
    )

    plt.xlabel("Lebar Gambar (piksel)")
    plt.ylabel("Tinggi Gambar (piksel)")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "eda_resolution.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # ======================================
    # SIMPAN DATA RESOLUSI
    # ======================================

    df.to_csv(
        OUTPUT_DIR / "resolution_data.csv",
        index=False
    )

    print("\nHasil berhasil disimpan:")
    print("- outputs/eda_resolution.png")
    print("- outputs/resolution_data.csv")


if __name__ == "__main__":
    analyze_resolution()
