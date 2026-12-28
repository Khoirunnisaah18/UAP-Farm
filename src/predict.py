
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path.cwd()

MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_rice_pest.keras"

DATA_DIR = BASE_DIR / "data"

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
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

_model = None


# ==========================================
# MENCARI GAMBAR OTOMATIS
# ==========================================

def find_image(image_name):

    image_path = Path(image_name.strip().strip('"'))

    # Jika pengguna memasukkan lokasi lengkap
    if image_path.is_file():
        return image_path

    # Jika lokasi relatif terhadap folder project
    local_path = BASE_DIR / image_path

    if local_path.is_file():
        return local_path

    # Cari berdasarkan nama file di dalam folder data
    target_name = image_path.name.lower()

    print("\nMencari gambar di folder dataset...")

    matches = [
        path for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.name.lower() == target_name
        and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    if not matches:
        return None

    # Utamakan gambar hasil preprocessing
    matches.sort(
        key=lambda path: (
            "processed" not in str(path).lower(),
            str(path).lower()
        )
    )

    print(f"\nDitemukan {len(matches)} file yang cocok.")

    for path in matches:
        print(f"- {path}")

    return matches[0]


# ==========================================
# MEMUAT MODEL
# ==========================================

def load_model():

    global _model

    if _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {MODEL_PATH}"
            )

        print("Memuat model MobileNetV2...")

        _model = tf.keras.models.load_model(
            MODEL_PATH
        )

        print("Model berhasil dimuat.")

    return _model


# ==========================================
# PREDIKSI GAMBAR
# ==========================================

def predict_image(image):

    model = load_model()

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    top_indices = np.argsort(
        predictions
    )[::-1][:3]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "class": CLASS_NAMES[int(index)],
            "confidence": float(
                predictions[index] * 100
            )
        })

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(
            predictions[predicted_index] * 100
        ),
        "top_predictions": top_predictions
    }


# ==========================================
# PROGRAM UTAMA
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("SISTEM PREDIKSI HAMA PADI")
    print("=" * 55)

    image_name = input(
        "\nMasukkan nama atau lokasi gambar: "
    )

    image_path = find_image(image_name)

    if image_path is None:

        print("\nGAMBAR TIDAK DITEMUKAN.")
        print("Periksa nama dan ekstensi file.")
        print("Pastikan gambar berada di dalam folder data.")

    else:

        print(f"\nGambar ditemukan: {image_path}")

        result = predict_image(image_path)

        print("\n" + "=" * 55)
        print("HASIL PREDIKSI")
        print("=" * 55)

        print(
            f"Kelas: {result['predicted_class']}"
        )

        print(
            f"Confidence: {result['confidence']:.2f}%"
        )

        print("\nTOP 3 PREDIKSI")

        for item in result["top_predictions"]:

            print(
                f"{item['class']}: "
                f"{item['confidence']:.2f}%"
            )

        print("\nPrediksi selesai.")
