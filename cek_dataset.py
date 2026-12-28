
from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_DIR = Path("dataset")

extensions = {".jpg", ".jpeg", ".png", ".webp"}

class_counts = Counter()
corrupt_images = []

for folder in DATASET_DIR.iterdir():
    if not folder.is_dir():
        continue

    images = [
        file for file in folder.rglob("*")
        if file.suffix.lower() in extensions
    ]

    class_counts[folder.name] = len(images)

    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            corrupt_images.append(str(image_path))

print("=" * 50)
print("HASIL PEMERIKSAAN DATASET")
print("=" * 50)

total = sum(class_counts.values())

print(f"Total gambar : {total}")
print(f"Jumlah kelas : {len(class_counts)}")

print("\nJumlah gambar setiap kelas:")

for name, count in sorted(class_counts.items()):
    print(f"{name:20s}: {count}")

print(f"\nGambar rusak: {len(corrupt_images)}")
print("=" * 50)

