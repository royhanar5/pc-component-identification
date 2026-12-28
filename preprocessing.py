
import tensorflow as tf
from pathlib import Path

# ==================================================
# KONFIGURASI
# ==================================================

DATASET_DIR = Path("dataset_split")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

# ==================================================
# LOAD DATASET
# ==================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# ==================================================
# INFORMASI KELAS
# ==================================================

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nDaftar kelas:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

print("\nJumlah kelas:", num_classes)

# ==================================================
# NORMALISASI
# ==================================================

normalization = tf.keras.layers.Rescaling(1./255)

train_ds = train_ds.map(
    lambda x, y: (normalization(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
)

val_ds = val_ds.map(
    lambda x, y: (normalization(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    lambda x, y: (normalization(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
)

# ==================================================
# PREFETCH
# ==================================================

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# ==================================================
# VALIDASI
# ==================================================

for images, labels in train_ds.take(1):
    print("\nBentuk batch gambar:", images.shape)
    print("Bentuk batch label:", labels.shape)
    print("Nilai minimum piksel:", tf.reduce_min(images).numpy())
    print("Nilai maksimum piksel:", tf.reduce_max(images).numpy())

print("\nPreprocessing berhasil!")
