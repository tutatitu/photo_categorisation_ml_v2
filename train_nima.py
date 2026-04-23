"""
NIMA (Neural Image Assessment) — модель оценки эстетического качества фотографий.

Архитектура: MobileNetV2 (ImageNet) -> GAP -> Dropout(0.75) -> Dense(10, softmax)
Loss: Earth Mover's Distance (EMD)
Датасет: AVA (Aesthetic Visual Analysis) — ~255K фото с оценками 1-10

Подготовка данных:
  1. Скачать AVA dataset images:
     https://academictorrents.com/details/71631f83b11d3d79d8f84efe0a7e12f0ac001460
  2. Скачать AVA.txt (разметка):
     https://github.com/mtobeiyf/ava_downloader
  3. Положить изображения в ./ava/images/
  4. Положить AVA.txt в ./ava/AVA.txt

Запуск:
  python train_nima.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

AVA_LABELS = "./ava/AVA.txt"
AVA_IMAGES = "./ava/images/"
MODEL_PATH = "nima_model.h5"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINETUNE = 20
FINE_TUNE_FROM = 100


def emd_loss(y_true, y_pred):
    """Earth Mover's Distance — расстояние между распределениями оценок."""
    cdf_true = tf.cumsum(y_true, axis=-1)
    cdf_pred = tf.cumsum(y_pred, axis=-1)
    return tf.sqrt(tf.reduce_mean(tf.square(cdf_true - cdf_pred), axis=-1))


def create_nima_model():
    """NIMA: MobileNetV2 backbone + head предсказания распределения оценок 1-10."""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.75)(x)
    output = Dense(10, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model, base_model


def load_ava_labels(labels_path, images_dir, max_samples=None):
    """
    Парсинг AVA.txt.

    Формат строки:
      index  image_id  s1 s2 ... s10  tag1 tag2  challenge_id
    s1..s10 — кол-во голосов за оценки 1-10, из них строим распределение.
    """
    data = []
    with open(labels_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 12:
                continue

            image_id = parts[1]
            scores = [int(s) for s in parts[2:12]]
            total = sum(scores)
            if total == 0:
                continue

            dist = [s / total for s in scores]
            mean = sum((i + 1) * d for i, d in enumerate(dist))
            img_path = os.path.join(images_dir, f"{image_id}.jpg")

            if os.path.exists(img_path):
                data.append({"path": img_path, "dist": dist, "mean": mean})

    if max_samples:
        np.random.shuffle(data)
        data = data[:max_samples]

    print(f"Loaded {len(data)} samples from AVA")
    return data


class AVAGenerator(tf.keras.utils.Sequence):
    """Keras-генератор для AVA."""

    def __init__(self, data, batch_size=32, img_size=(224, 224), augment=False):
        self.data = data
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment
        self.indices = np.arange(len(data))

    def __len__(self):
        return len(self.data) // self.batch_size

    def on_epoch_end(self):
        if self.augment:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        images, labels = [], []

        for i in batch_idx:
            item = self.data[i]
            try:
                img = Image.open(item["path"]).convert("RGB").resize(self.img_size)
                arr = np.array(img, dtype=np.float32) / 255.0

                if self.augment and np.random.random() > 0.5:
                    arr = np.fliplr(arr)

                images.append(arr)
                labels.append(item["dist"])
            except Exception:
                images.append(np.zeros((*self.img_size, 3), dtype=np.float32))
                labels.append([0.1] * 10)

        return np.array(images), np.array(labels)


def predict_quality(model, image_path):
    """Предсказание эстетической оценки для одного изображения.

    Returns:
        dict: score (1-10), normalized (0-1), distribution (list[float]).
    """
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)

    dist = model.predict(arr, verbose=0)[0]
    mean_score = sum((i + 1) * d for i, d in enumerate(dist))

    return {
        "score": round(mean_score, 2),
        "normalized": round((mean_score - 1) / 9, 4),
        "distribution": dist.tolist(),
    }


def train():
    data = load_ava_labels(AVA_LABELS, AVA_IMAGES)
    if not data:
        print("No data loaded. Check AVA_LABELS / AVA_IMAGES paths.")
        return

    np.random.shuffle(data)
    split = int(len(data) * 0.9)
    train_data, val_data = data[:split], data[split:]
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    train_gen = AVAGenerator(train_data, BATCH_SIZE, IMG_SIZE, augment=True)
    val_gen = AVAGenerator(val_data, BATCH_SIZE, IMG_SIZE, augment=False)

    model, base_model = create_nima_model()

    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    # ── Phase 1: head only ──────────────────────────────────────
    print("\n" + "=" * 50)
    print("PHASE 1: Training NIMA head (base frozen)")
    print("=" * 50)

    model.compile(optimizer=Adam(learning_rate=1e-3), loss=emd_loss, metrics=["mae"])
    model.summary()

    history1 = model.fit(
        train_gen, validation_data=val_gen, epochs=EPOCHS_HEAD, callbacks=callbacks
    )

    # ── Phase 2: fine-tune ──────────────────────────────────────
    print("\n" + "=" * 50)
    print(f"PHASE 2: Fine-tuning (unfreezing from layer {FINE_TUNE_FROM})")
    print("=" * 50)

    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_FROM]:
        layer.trainable = False

    model.compile(optimizer=Adam(learning_rate=1e-5), loss=emd_loss, metrics=["mae"])

    total_epochs = EPOCHS_HEAD + EPOCHS_FINETUNE
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=total_epochs,
        initial_epoch=len(history1.epoch),
        callbacks=callbacks,
    )

    # ── Evaluation ──────────────────────────────────────────────
    print("\nSample predictions (val):")
    for item in val_data[:10]:
        result = predict_quality(model, item["path"])
        print(f"  Predicted: {result['score']:.2f}, Actual: {item['mean']:.2f}")

    # ── Plot ────────────────────────────────────────────────────
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    plt.figure(figsize=(10, 5))
    plt.plot(loss, label="train")
    plt.plot(val_loss, label="val")
    plt.axvline(
        x=EPOCHS_HEAD - 1, color="gray", linestyle="--", label="fine-tune start"
    )
    plt.title("NIMA Training — EMD Loss")
    plt.xlabel("Epoch")
    plt.ylabel("EMD Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("nima_training_history.png", dpi=150, bbox_inches="tight")
    plt.show()

    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
