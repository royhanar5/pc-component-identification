
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


TEST_DIR = "dataset_split/test"
MODEL_DIR = "models"
RESULT_DIR = "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

os.makedirs(RESULT_DIR, exist_ok=True)

print("=" * 60)
print("EVALUASI MODEL CNN DAN MOBILENETV2")
print("=" * 60)



test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = test_ds.class_names
num_classes = len(class_names)

print("\nJumlah gambar test :", len(test_ds.file_paths))
print("Jumlah kelas       :", num_classes)
print("Nama kelas         :", class_names)



y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

print("\nJumlah label test:", len(y_true))



def evaluate_model(model_path, model_name):

    print("\n" + "=" * 60)
    print("EVALUASI:", model_name)
    print("=" * 60)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    model = tf.keras.models.load_model(model_path)

    predictions = model.predict(test_ds, verbose=1)

    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\nHASIL EVALUASI")
    print("-" * 40)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        f"{RESULT_DIR}/{model_name.lower()}_classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(num_classes)
    )

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        f"{RESULT_DIR}/{model_name.lower()}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }



cnn_result = evaluate_model(
    model_path=f"{MODEL_DIR}/best_cnn.keras",
    model_name="CNN"
)



mobilenet_result = evaluate_model(
    model_path=f"{MODEL_DIR}/best_mobilenetv2.keras",
    model_name="MobileNetV2"
)



results = pd.DataFrame([
    cnn_result,
    mobilenet_result
])

print("\n" + "=" * 60)
print("PERBANDINGAN HASIL EVALUASI")
print("=" * 60)

print(results.to_string(index=False))

results.to_csv(
    f"{RESULT_DIR}/model_comparison.csv",
    index=False
)



metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

comparison = results.set_index("Model")[metrics] * 100

ax = comparison.plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 100),
    width=0.7
)

plt.title("Perbandingan Performa CNN dan MobileNetV2")
plt.xlabel("Model")
plt.ylabel("Skor (%)")
plt.xticks(rotation=0)
plt.legend(title="Metrik")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/model_comparison.png",
    dpi=300
)

plt.close()



with open(
    f"{RESULT_DIR}/model_comparison.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results.to_dict(orient="records"),
        file,
        indent=4
    )


print("\n" + "=" * 60)
print("EVALUASI SELESAI")
print("=" * 60)

print("\nSeluruh hasil tersimpan di folder:", RESULT_DIR)

print("\nFile yang dihasilkan:")
print("- model_comparison.csv")
print("- model_comparison.json")
print("- model_comparison.png")
print("- cnn_classification_report.csv")
print("- mobilenetv2_classification_report.csv")
print("- cnn_confusion_matrix.png")
print("- mobilenetv2_confusion_matrix.png")
