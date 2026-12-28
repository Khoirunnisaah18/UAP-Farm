
import numpy as np
import tensorflow as tf
import cv2


def generate_gradcam(image, model, image_size=(224, 224)):

    # 1. Persiapkan gambar
    image = image.convert("RGB")
    resized_image = image.resize(image_size)

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    input_tensor = tf.convert_to_tensor(
        np.expand_dims(image_array, axis=0)
    )

    # 2. Ambil backbone
    backbone = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    # 3. Buat model Grad-CAM dari backbone
    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=backbone.get_layer("out_relu").output
    )

    # 4. Jalankan backbone dan hitung gradient
    with tf.GradientTape() as tape:

        tape.watch(input_tensor)

        # Jalankan preprocessing dan backbone
        x = model.get_layer("sequential")(input_tensor)
        x = model.get_layer("rescaling")(x)

        feature_maps = grad_model(
            x,
            training=False
        )

        # Teruskan feature map ke classifier
        x = model.get_layer("global_average_pooling2d")(feature_maps)
        x = model.get_layer("dropout")(x, training=False)
        x = model.get_layer("dense")(x)
        x = model.get_layer("dropout_1")(x, training=False)
        predictions = model.get_layer("dense_1")(x)

        predicted_class = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_class]

    # 5. Hitung gradient terhadap feature map
    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:
        raise ValueError("Gradien tidak berhasil dihitung.")

    # 6. Hitung bobot Grad-CAM
    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_maps = feature_maps[0]

    heatmap = tf.reduce_sum(
        feature_maps * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / (max_value + 1e-10),
        tf.zeros_like(heatmap)
    )

    heatmap = heatmap.numpy()

    # 7. Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        image_size
    )

    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # 8. Overlay
    original = np.array(resized_image)

    original_bgr = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "predicted_class": int(predicted_class.numpy()),
        "confidence": float(
            tf.reduce_max(predictions[0]).numpy()
        ) * 100
    }
