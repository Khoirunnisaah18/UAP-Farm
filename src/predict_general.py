
import numpy as np
import streamlit as st

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)


@st.cache_resource
def load_general_model():
    """
    Memuat MobileNetV2 pretrained ImageNet.
    Model akan disimpan dalam cache agar tidak dimuat berulang.
    """
    model = MobileNetV2(
        weights="imagenet",
        include_top=True,
        input_shape=(224, 224, 3)
    )

    return model


def predict_general(image):
    """
    Melakukan klasifikasi gambar umum menggunakan ImageNet.
    Menghasilkan 5 prediksi teratas.
    """

    model = load_general_model()

    # Konversi gambar ke RGB
    image = image.convert("RGB")

    # Resize gambar
    image = image.resize((224, 224))

    # Konversi ke array
    image_array = np.array(image, dtype=np.float32)

    # Preprocessing MobileNetV2
    image_array = preprocess_input(image_array)

    # Tambahkan batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Prediksi
    predictions = model.predict(image_array, verbose=0)

    # Ambil 5 prediksi teratas
    results = decode_predictions(predictions, top=5)[0]

    output = []

    for _, class_name, confidence in results:
        output.append({
            "class": class_name.replace("_", " ").title(),
            "confidence": float(confidence * 100)
        })

    return output
