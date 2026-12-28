
from pathlib import Path
from collections import Counter

# ==========================================
# KONFIGURASI DATASET
# ==========================================

BASE_DIR = Path("data/raw/DatasetRP11/RP11/RP11")

IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_classes():
    classes_file = LABEL_DIR / "train" / "classes.txt"

    if not classes_file.exists():
        classes_file = next(LABEL_DIR.rglob("classes.txt"), None)

    if classes_file is None:
        raise FileNotFoundError("File classes.txt tidak ditemukan.")

    return [
        line.strip()
        for line in classes_file.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


def check_dataset():

    print("=" * 55)
    print("PEMERIKSAAN DATASET RP11")
    print("=" * 55)

    print(f"\nLokasi dataset: {BASE_DIR}")

    classes = load_classes()

    print("\nDAFTAR KELAS HAMA")
    for index, class_name in enumerate(classes):
        print(f"{index}: {class_name}")

    total_images = 0
    total_objects = 0
    missing_labels = 0
    invalid_labels = 0

    class_counts = Counter()
    split_counts = Counter()
    missing_examples = []

    # ==========================================
    # PEMERIKSAAN TRAIN, VAL, TEST
    # ==========================================

    for split in ["train", "val", "test"]:

        image_split = IMAGE_DIR / split
        label_split = LABEL_DIR / split

        if not image_split.exists():
            print(f"\nFolder gambar {split} tidak ditemukan.")
            continue

        if not label_split.exists():
            print(f"\nFolder label {split} tidak ditemukan.")
            continue

        image_files = [
            path for path in image_split.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        split_counts[split] = len(image_files)
        print(f"\nMemeriksa {split}: {len(image_files)} gambar")

        for image_path in image_files:

            total_images += 1

            label_path = (
                label_split / image_path.relative_to(image_split)
            ).with_suffix(".txt")

            if not label_path.exists():
                missing_labels += 1

                if len(missing_examples) < 10:
                    missing_examples.append(image_path.name)

                continue

            try:
                lines = label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()

                for line in lines:

                    if not line.strip():
                        continue

                    values = line.split()

                    if len(values) != 5:
                        invalid_labels += 1
                        continue

                    try:
                        class_id = int(values[0])
                        x_center, y_center, width, height = map(
                            float, values[1:]
                        )
                    except ValueError:
                        invalid_labels += 1
                        continue

                    if not (
                        0 <= class_id < len(classes)
                        and 0 <= x_center <= 1
                        and 0 <= y_center <= 1
                        and 0 < width <= 1
                        and 0 < height <= 1
                        and 0 <= x_center - width / 2
                        and x_center + width / 2 <= 1
                        and 0 <= y_center - height / 2
                        and y_center + height / 2 <= 1
                    ):
                        invalid_labels += 1
                        continue

                    class_counts[class_id] += 1
                    total_objects += 1

            except Exception as error:
                print(f"Error membaca {label_path}: {error}")
                invalid_labels += 1

    # ==========================================
    # HASIL PEMERIKSAAN
    # ==========================================

    print("\n" + "=" * 55)
    print("HASIL PEMERIKSAAN DATASET")
    print("=" * 55)

    print(f"Total gambar       : {total_images}")
    print(f"Total kelas        : {len(classes)}")
    print(f"Total objek valid  : {total_objects}")
    print(f"Gambar tanpa label : {missing_labels}")
    print(f"Anotasi tidak valid: {invalid_labels}")

    print("\nDISTRIBUSI GAMBAR PER SPLIT")
    for split, count in split_counts.items():
        print(f"{split:10}: {count}")

    print("\nDISTRIBUSI OBJEK PER KELAS")
    for class_id, class_name in enumerate(classes):
        print(
            f"{class_id:2}. {class_name:20}: "
            f"{class_counts[class_id]}"
        )

    if missing_examples:
        print("\nCONTOH GAMBAR TANPA LABEL")
        for name in missing_examples:
            print(f"- {name}")

    print("\n" + "=" * 55)

    if (
        total_images > 0
        and total_objects > 0
        and missing_labels == 0
        and invalid_labels == 0
    ):
        print("STATUS: DATASET BERHASIL DIPERIKSA")
    else:
        print("STATUS: DATASET MEMERLUKAN PEMERIKSAAN LANJUT")

    print("=" * 55)


if __name__ == "__main__":
    check_dataset()
