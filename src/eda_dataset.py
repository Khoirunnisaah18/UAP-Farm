
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# ==========================================
# 1. KONFIGURASI DATASET
# ==========================================

BASE_DIR = Path("data/raw/DatasetRP11/RP11/RP11")

IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ==========================================
# 2. MEMBACA NAMA KELAS
# ==========================================

def load_classes():

    classes_file = LABEL_DIR / "train" / "classes.txt"

    if not classes_file.exists():
        classes_file = next(
            LABEL_DIR.rglob("classes.txt"),
            None
        )

    if classes_file is None:
        raise FileNotFoundError(
            "File classes.txt tidak ditemukan!"
        )

    classes = [
        line.strip()
        for line in classes_file.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    print(f"Berhasil membaca {len(classes)} kelas.")

    return classes


classes = load_classes()


# ==========================================
# 3. MENCARI GAMBAR BERDASARKAN KELAS
# ==========================================

def find_class_examples():

    examples = {}

    for split in ["train", "val", "test"]:

        label_folder = LABEL_DIR / split
        image_folder = IMAGE_DIR / split

        if not label_folder.exists() or not image_folder.exists():
            continue

        for label_path in sorted(label_folder.glob("*.txt")):

            if label_path.name.lower() == "classes.txt":
                continue

            image_path = None

            for ext in IMAGE_EXTENSIONS:

                candidate = image_folder / (
                    label_path.stem + ext
                )

                if candidate.exists():
                    image_path = candidate
                    break

            if image_path is None:
                continue

            try:
                lines = label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()

                for line in lines:

                    values = line.split()

                    if len(values) != 5:
                        continue

                    class_id = int(values[0])

                    if 0 <= class_id < len(classes):

                        if class_id not in examples:

                            examples[class_id] = (
                                image_path,
                                label_path
                            )

            except (ValueError, OSError):
                continue

        if len(examples) == len(classes):
            break

    return examples


# ==========================================
# 4. MEMBUAT VISUALISASI BOUNDING BOX
# ==========================================

def visualize_dataset():

    print("\n" + "=" * 55)
    print("VISUALISASI DATASET RP11")
    print("=" * 55)

    examples = find_class_examples()

    print(
        f"\nJumlah kelas yang ditemukan: "
        f"{len(examples)} dari {len(classes)}"
    )

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(20, 15)
    )

    axes = axes.flatten()

    for class_id, ax in enumerate(axes):

        if class_id >= len(classes):
            ax.axis("off")
            continue

        if class_id not in examples:

            ax.set_title(
                f"{classes[class_id]}\nGambar tidak ditemukan"
            )

            ax.axis("off")
            continue

        image_path, label_path = examples[class_id]

        try:

            image = Image.open(image_path).convert("RGB")

            width, height = image.size

            draw = ImageDraw.Draw(image)

            lines = label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            object_count = 0

            for line in lines:

                values = line.split()

                if len(values) != 5:
                    continue

                try:

                    box_class = int(values[0])

                    x_center, y_center, box_width, box_height = (
                        map(float, values[1:])
                    )

                except ValueError:
                    continue

                if not (0 <= box_class < len(classes)):
                    continue

                # Konversi koordinat YOLO ke piksel

                x1 = int(
                    (x_center - box_width / 2) * width
                )

                y1 = int(
                    (y_center - box_height / 2) * height
                )

                x2 = int(
                    (x_center + box_width / 2) * width
                )

                y2 = int(
                    (y_center + box_height / 2) * height
                )

                # Menggambar bounding box

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="red",
                    width=3
                )

                # Memberikan nama kelas

                draw.text(
                    (x1, max(0, y1 - 15)),
                    classes[box_class],
                    fill="yellow"
                )

                object_count += 1

            ax.imshow(image)

            ax.set_title(
                f"{classes[class_id]}\n"
                f"{image_path.name} | "
                f"{object_count} objek",
                fontsize=10,
                fontweight="bold"
            )

            ax.axis("off")

            print(
                f"Berhasil: {classes[class_id]} "
                f"- {image_path.name}"
            )

        except Exception as error:

            print(
                f"Gagal membaca {image_path.name}: {error}"
            )

            ax.axis("off")

    # ======================================
    # 5. PENGATURAN TAMPILAN
    # ======================================

    fig.suptitle(
        "VISUALISASI DATASET RP11\n"
        "Deteksi Hama Padi Menggunakan Bounding Box",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    # ======================================
    # 6. MENYIMPAN HASIL VISUALISASI
    # ======================================

    output_path = OUTPUT_DIR / "eda_bounding_box.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\n" + "=" * 55)
    print("VISUALISASI BERHASIL")
    print("=" * 55)

    print(f"Lokasi hasil: {output_path}")

    plt.show()

    plt.close(fig)


# ==========================================
# 7. PROGRAM UTAMA
# ==========================================

if __name__ == "__main__":
    visualize_dataset()
