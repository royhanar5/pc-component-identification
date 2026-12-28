
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

SOURCE_DIR = Path("dataset")
OUTPUT_DIR = Path("dataset_split")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RANDOM_STATE = 42

# Persiapan folder output
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

classes = sorted([
    folder for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
])

total_images = 0

for class_dir in classes:
    images = [
        file for file in class_dir.rglob("*")
        if file.suffix.lower() in EXTENSIONS
    ]

    if len(images) < 3:
        print(f"Kelas dilewati: {class_dir.name}")
        continue

    # 70% training, 30% sementara
    train_files, temp_files = train_test_split(
        images,
        test_size=0.30,
        random_state=RANDOM_STATE
    )

    # 15% validation, 15% testing
    val_files, test_files = train_test_split(
        temp_files,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }

    print(f"\nKelas: {class_dir.name}")

    for split_name, files in splits.items():
        destination = OUTPUT_DIR / split_name / class_dir.name
        destination.mkdir(parents=True, exist_ok=True)

        for index, file in enumerate(files):
            new_name = f"{index:05d}_{file.name}"
            shutil.copy2(file, destination / new_name)

        print(f"{split_name:8s}: {len(files)} gambar")
        total_images += len(files)

print("\n" + "=" * 45)
print("PEMBAGIAN DATASET SELESAI")
print("=" * 45)
print(f"Total gambar diproses: {total_images}")
print(f"Jumlah kelas: {len(classes)}")
print(f"Lokasi hasil: {OUTPUT_DIR.resolve()}")
