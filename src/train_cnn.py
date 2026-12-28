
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
print("PELATIHAN MODEL CNN - DATASET RP11")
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

print("\nJumlah kelas:", len(class_names))
print("Class weight berhasil dimuat.")

# ==========================================
# MEMUAT DATASET
# ==========================================

print("\nMemuat dataset train...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

print("\nMemuat dataset validation...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=class_names,
    label_mode="int",
    shuffle=False
)

print("\nMemuat dataset test...")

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

print("\nSemua dataset berhasil dimuat.")

# ==========================================
# MEMBANGUN MODEL CNN
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
], name="data_augmentation")

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    data_augmentation,
    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, (3, 3), activation="relu",
                  padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu",
                  padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu",
                  padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(256, (3, 3), activation="relu",
                  padding="same"),
    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(len(class_names), activation="softmax")
], name="CNN_RP11")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nArsitektur model CNN:")
model.summary()

# ==========================================
# CALLBACK
# ==========================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "cnn_rice_pest.keras",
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
        min_lr=0.00001,
        verbose=1
    )
]

# ==========================================
# TRAINING
# ==========================================

print("\nMemulai training CNN...")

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

with open(OUTPUT_DIR / "cnn_history.json", "w") as file:
    json.dump(history_data, file, indent=4)

print("\n" + "=" * 55)
print("TRAINING CNN SELESAI")
print("=" * 55)

print("Model tersimpan : models/cnn_rice_pest.keras")
print("History tersimpan: outputs/cnn_history.json")
