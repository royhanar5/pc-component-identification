
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, callbacks

# ============================================================
# 1. KONFIGURASI
# ============================================================

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001

DATA_DIR = Path("dataset_split")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("=" * 60)
print("TRAINING MODEL MOBILENETV2")
print("=" * 60)

# ============================================================
# 2. LOAD DATASET
# ============================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nJumlah kelas:", num_classes)
print("Nama kelas:", class_names)

with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

# ============================================================
# 3. CLASS WEIGHTS
# ============================================================

class_counts = np.zeros(num_classes, dtype=np.int64)

for _, labels in train_ds:
    class_counts += np.bincount(
        labels.numpy(),
        minlength=num_classes
    )

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=np.repeat(np.arange(num_classes), class_counts)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:")
for name, weight in zip(class_names, weights):
    print(f"{name:15s}: {weight:.4f}")

# ============================================================
# 4. DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
], name="data_augmentation")

# ============================================================
# 5. LOAD MOBILENETV2 PRETRAINED
# ============================================================

print("\nMemuat MobileNetV2 pretrained ImageNet...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Membekukan backbone
base_model.trainable = False

print("MobileNetV2 berhasil dimuat.")
print("Trainable backbone:", base_model.trainable)

# ============================================================
# 6. MEMBANGUN MODEL
# ============================================================

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

# MobileNetV2 membutuhkan preprocessing -1 sampai 1
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# Feature extraction
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="MobileNetV2"
)

# ============================================================
# 7. COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============================================================
# 8. CALLBACKS
# ============================================================

callback_list = [
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_mobilenetv2.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

# ============================================================
# 9. TRAINING
# ============================================================

print("\nMemulai training MobileNetV2...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callback_list,
    verbose=1
)

# ============================================================
# 10. SIMPAN HASIL
# ============================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    MODEL_DIR / "mobilenetv2_history.csv",
    index=False
)

model.save(MODEL_DIR / "mobilenetv2_final.keras")

# ============================================================
# 11. HASIL AKHIR
# ============================================================

best_epoch = int(np.argmin(history.history["val_loss"]))

print("\n" + "=" * 60)
print("TRAINING MOBILENETV2 SELESAI")
print("=" * 60)

print(f"Epoch terbaik       : {best_epoch + 1}")
print(f"Training Accuracy  : {history.history['accuracy'][best_epoch]:.4f}")
print(f"Validation Accuracy: {history.history['val_accuracy'][best_epoch]:.4f}")
print(f"Validation Loss    : {history.history['val_loss'][best_epoch]:.4f}")

print("\nFile yang berhasil disimpan:")
print("- models/best_mobilenetv2.keras")
print("- models/mobilenetv2_final.keras")
print("- models/mobilenetv2_history.csv")

print("\nEksperimen MobileNetV2 berhasil!")
