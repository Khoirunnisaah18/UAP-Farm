
import tensorflow as tf
from PIL import Image
from pathlib import Path

from src.gradcam import generate_gradcam

# Lokasi model
MODEL_PATH = Path("models/mobilenetv2_rice_pest.keras")

# Lokasi dataset yang benar
DATA_PATH = Path(
    "data/processed/rice_pest_classification/test"
)

print("=" * 50)
print("PENGUJIAN GRAD-CAM MOBILE NET V2")
print("=" * 50)

# Cari gambar
image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]

image_files = []

for extension in image_extensions:
    image_files.extend(DATA_PATH.rglob(extension))

if not image_files:
    raise FileNotFoundError(
        f"Tidak ditemukan gambar di {DATA_PATH}"
    )

print("Jumlah gambar ditemukan:", len(image_files))

# Load model
print("\nMemuat model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Pilih gambar pertama
image_path = image_files[0]

print("Gambar yang digunakan:", image_path)

image = Image.open(image_path).convert("RGB")

# Generate Grad-CAM
print("\nMenghasilkan visualisasi Grad-CAM...")

result = generate_gradcam(image, model)

# Simpan hasil
OUTPUT_PATH = Path("outputs")
OUTPUT_PATH.mkdir(exist_ok=True)

Image.fromarray(result["heatmap"]).save(
    OUTPUT_PATH / "gradcam_heatmap.png"
)

Image.fromarray(result["overlay"]).save(
    OUTPUT_PATH / "gradcam_overlay.png"
)

print("\n" + "=" * 50)
print("GRAD-CAM BERHASIL!")
print("=" * 50)

print("Prediksi kelas indeks:", result["predicted_class"])
print("Confidence:", round(result["confidence"], 2), "%")

print("\nHasil visualisasi:")
print("outputs/gradcam_heatmap.png")
print("outputs/gradcam_overlay.png")
