
from pathlib import Path
from PIL import Image
import csv
import math

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path("data/raw/DatasetRP11/RP11/RP11")

IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

OUTPUT_DIR = Path(
    "data/processed/rice_pest_classification"
)

IMAGE_SIZE = (224, 224)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif"
}

SPLITS = ["train", "val", "test"]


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
            "File classes.txt tidak ditemukan."
        )

    classes = [
        line.strip()
        for line in classes_file.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    print(f"Jumlah kelas: {len(classes)}")

    return classes


# ==========================================
# 3. MEMUAT DAN MEMOTONG GAMBAR
# ==========================================

def crop_object(image, values):

    class_id = int(values[0])

    x_center, y_center, box_width, box_height = (
        map(float, values[1:])
    )

    width, height = image.size

    # Konversi koordinat YOLO ke koordinat piksel

    x1 = math.floor(
        (x_center - box_width / 2) * width
    )

    y1 = math.floor(
        (y_center - box_height / 2) * height
    )

    x2 = math.ceil(
        (x_center + box_width / 2) * width
    )

    y2 = math.ceil(
        (y_center + box_height / 2) * height
    )

    # Membatasi koordinat agar tidak keluar gambar

    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None, class_id

    cropped = image.crop((x1, y1, x2, y2))

    return cropped, class_id


# ==========================================
# 4. MENYERAGAMKAN UKURAN GAMBAR
# ==========================================

def resize_image(image):

    image = image.convert("RGB")

    # Mempertahankan proporsi gambar dengan padding

    image.thumbnail(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        IMAGE_SIZE,
        (128, 128, 128)
    )

    x_offset = (IMAGE_SIZE[0] - image.width) // 2
    y_offset = (IMAGE_SIZE[1] - image.height) // 2

    canvas.paste(image, (x_offset, y_offset))

    return canvas


# ==========================================
# 5. PROSES PREPROCESSING
# ==========================================

def prepare_dataset():

    print("=" * 55)
    print("PREPROCESSING DATASET RP11")
    print("=" * 55)

    classes = load_classes()

    total_objects = 0
    invalid_objects = 0
    missing_labels = 0

    split_counts = {
        split: 0 for split in SPLITS
    }

    csv_records = []

    for split in SPLITS:

        print(f"\nMemproses dataset: {split}")

        image_folder = IMAGE_DIR / split
        label_folder = LABEL_DIR / split

        if not image_folder.exists():
            print(f"Folder gambar tidak ditemukan: {image_folder}")
            continue

        if not label_folder.exists():
            print(f"Folder label tidak ditemukan: {label_folder}")
            continue

        label_files = sorted(
            label_folder.glob("*.txt")
        )

        for label_path in label_files:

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
                missing_labels += 1
                continue

            try:

                with Image.open(image_path) as source:
                    image = source.convert("RGB")

                lines = label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()

                object_number = 0

                for line in lines:

                    values = line.split()

                    if len(values) != 5:
                        invalid_objects += 1
                        continue

                    try:

                        class_id = int(values[0])

                        coordinates = list(
                            map(float, values[1:])
                        )

                        # Validasi anotasi

                        if not (
                            0 <= class_id < len(classes)
                            and all(
                                math.isfinite(value)
                                for value in coordinates
                            )
                        ):
                            invalid_objects += 1
                            continue

                        x_center, y_center, box_width, box_height = coordinates

                        if not (
                            0 <= x_center <= 1
                            and 0 <= y_center <= 1
                            and 0 < box_width <= 1
                            and 0 < box_height <= 1
                            and x_center - box_width / 2 >= 0
                            and x_center + box_width / 2 <= 1
                            and y_center - box_height / 2 >= 0
                            and y_center + box_height / 2 <= 1
                        ):
                            invalid_objects += 1
                            continue

                    except ValueError:
                        invalid_objects += 1
                        continue

                    # Crop objek

                    cropped, class_id = crop_object(
                        image,
                        values
                    )

                    if cropped is None:
                        invalid_objects += 1
                        continue

                    # Resize menjadi 224 x 224

                    processed = resize_image(cropped)

                    class_name = classes[class_id]

                    output_folder = (
                        OUTPUT_DIR / split / class_name
                    )

                    output_folder.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    object_number += 1

                    output_name = (
                        f"{image_path.stem}_obj"
                        f"{object_number:03d}.jpg"
                    )

                    output_path = output_folder / output_name

                    processed.save(
                        output_path,
                        format="JPEG",
                        quality=95
                    )

                    total_objects += 1
                    split_counts[split] += 1

                    csv_records.append({
                        "split": split,
                        "filename": output_name,
                        "class_id": class_id,
                        "class_name": class_name,
                        "source_image": image_path.name,
                        "width": IMAGE_SIZE[0],
                        "height": IMAGE_SIZE[1]
                    })

            except Exception as error:

                print(
                    f"Gagal memproses {image_path.name}: {error}"
                )

        print(
            f"Objek berhasil diproses pada {split}: "
            f"{split_counts[split]}"
        )

    # ======================================
    # 6. MENYIMPAN METADATA
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = OUTPUT_DIR / "metadata.csv"

    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "split",
            "filename",
            "class_id",
            "class_name",
            "source_image",
            "width",
            "height"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(csv_records)

    # ======================================
    # 7. HASIL PREPROCESSING
    # ======================================

    print("\n" + "=" * 55)
    print("HASIL PREPROCESSING DATASET RP11")
    print("=" * 55)

    print(f"Total objek berhasil : {total_objects}")
    print(f"Anotasi tidak valid  : {invalid_objects}")
    print(f"Gambar tanpa pasangan: {missing_labels}")

    print("\nDISTRIBUSI HASIL PREPROCESSING")

    for split, count in split_counts.items():
        print(f"{split:10}: {count} gambar")

    print("\nLokasi dataset:")
    print(OUTPUT_DIR)

    print("\nMetadata:")
    print(metadata_path)

    print("\nPREPROCESSING SELESAI")


# ==========================================
# 8. PROGRAM UTAMA
# ==========================================

if __name__ == "__main__":
    prepare_dataset()
