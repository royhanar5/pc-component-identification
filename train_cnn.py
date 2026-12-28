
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
EPOCHS = 20
LEARNING_RATE = 0.001

DATA_DIR = Path("dataset_split")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("=" * 60)
print("TRAINING MODEL CUSTOM CNN")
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

# Simpan nama kelas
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
# 5. MEMBANGUN ARSITEKTUR CNN
# ============================================================

inputs = layers.Input(shape=(224, 224, 3))

# Augmentation dan normalisasi
x = data_augmentation(inputs)
x = layers.Rescaling(1./255)(x)

# Convolution Block 1
x = layers.Conv2D(
    32, (3, 3), padding="same", activation="relu"
)(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)

# Convolution Block 2
x = layers.Conv2D(
    64, (3, 3), padding="same", activation="relu"
)(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)

# Convolution Block 3
x = layers.Conv2D(
    128, (3, 3), padding="same", activation="relu"
)(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)

# Feature extraction
x = layers.GlobalAveragePooling2D()(x)

# Classification
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="Custom_CNN"
)

# ============================================================
# 6. COMPILE MODEL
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
# 7. CALLBACKS
# ============================================================

callback_list = [
    callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_cnn.keras"),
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
# 8. TRAINING
# ============================================================

print("\nMemulai training Custom CNN...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callback_list,
    verbose=1
)

# ============================================================
# 9. SIMPAN HASIL TRAINING
# ============================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    MODEL_DIR / "cnn_history.csv",
    index=False
)

# Simpan model final dengan bobot terbaik
model.save(MODEL_DIR / "cnn_final.keras")

# ============================================================
# 10. HASIL AKHIR
# ============================================================

best_epoch = int(np.argmin(history.history["val_loss"]))

print("\n" + "=" * 60)
print("TRAINING CUSTOM CNN SELESAI")
print("=" * 60)

print(f"Epoch terbaik     : {best_epoch + 1}")
print(f"Training Accuracy: {history.history['accuracy'][best_epoch]:.4f}")
print(f"Validation Accuracy: {history.history['val_accuracy'][best_epoch]:.4f}")
print(f"Validation Loss  : {history.history['val_loss'][best_epoch]:.4f}")

print("\nFile yang berhasil disimpan:")
print("- models/best_cnn.keras")
print("- models/cnn_final.keras")
print("- models/cnn_history.csv")
print("- models/class_names.json")

print("\nEksperimen CNN berhasil!")
