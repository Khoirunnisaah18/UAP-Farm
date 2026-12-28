
from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# KONFIGURASI
# ==========================================

DATA_DIR = Path("data/processed/rice_pest_classification")
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

print("=" * 55)
print("TRAINING MOBILENETV2 - DATASET RP11")
print("=" * 55)

# ==========================================
# MEMUAT CLASS WEIGHT
# ==========================================

with open(OUTPUT_DIR / "class_weights.json", "r") as file:
    weight_data = json.load(file)

class_names = weight_data["class_names"]

class_weights = {
    int(key): value
    for key, value in weight_data["class_weights"].items()
}

# ==========================================
# MEMUAT DATASET
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

print("\nDataset berhasil dimuat.")
print("Jumlah kelas:", len(class_names))

# ==========================================
# DATA AUGMENTATION
# ==========================================

augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
])

# ==========================================
# MEMUAT MOBILENETV2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Membekukan feature extractor
base_model.trainable = False

# ==========================================
# MEMBANGUN MODEL
# ==========================================

inputs = layers.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# Normalisasi sesuai MobileNetV2
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs,
    name="MobileNetV2_RP11"
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nArsitektur MobileNetV2:")
model.summary()

# ==========================================
# CALLBACK
# ==========================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "mobilenetv2_rice_pest.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
        verbose=1
    )
]

# ==========================================
# TRAINING
# ==========================================

print("\nMemulai training MobileNetV2...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ==========================================
# MENYIMPAN HISTORY
# ==========================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(OUTPUT_DIR / "mobilenet_history.json", "w") as file:
    json.dump(history_data, file, indent=4)

print("\n" + "=" * 55)
print("TRAINING MOBILENETV2 SELESAI")
print("=" * 55)

print("Model: models/mobilenetv2_rice_pest.keras")
print("History: outputs/mobilenet_history.json")
