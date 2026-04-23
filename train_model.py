"""
Обучение классификатора фотографий на MobileNetV2.

Двухфазное обучение:
  Phase 1 — обучение головы классификации (base заморожен)
  Phase 2 — fine-tuning последних слоёв base model

Категории: document, screenshot, food, landscape, portrait
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = "./balanced_dataset"
MODEL_PATH = "photo_classifier.h5"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINETUNE = 20
CLASSES = ["document", "screenshot", "food", "landscape", "portrait"]
NUM_CLASSES = len(CLASSES)
FINE_TUNE_FROM = 100  # ~155 layers total in MobileNetV2


def create_model():
    """MobileNetV2 + двухслойная голова классификации."""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model, base_model


def get_generators():
    """Генераторы данных с усиленной аугментацией для train."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        shear_range=0.1,
        channel_shift_range=20.0,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(BASE_DIR, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(BASE_DIR, "val"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
    )
    return train_gen, val_gen


def compute_class_weights():
    """Вычисление весов для борьбы с дисбалансом классов."""
    train_dir = os.path.join(BASE_DIR, "train")
    counts = []
    for cls in CLASSES:
        path = os.path.join(train_dir, cls)
        n = len(
            [f for f in os.listdir(path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        )
        counts.append(n)
    total = sum(counts)
    return {i: total / (NUM_CLASSES * c) for i, c in enumerate(counts)}


def train():
    train_gen, val_gen = get_generators()
    model, base_model = create_model()
    class_weights = compute_class_weights()
    print(f"Class weights: {class_weights}")

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    # ── Phase 1: head only ──────────────────────────────────────
    print("\n" + "=" * 50)
    print("PHASE 1: Training classification head (base frozen)")
    print("=" * 50)

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_HEAD,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # ── Phase 2: fine-tune base ─────────────────────────────────
    print("\n" + "=" * 50)
    print(f"PHASE 2: Fine-tuning (unfreezing from layer {FINE_TUNE_FROM})")
    print("=" * 50)

    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_FROM]:
        layer.trainable = False

    trainable = sum(1 for layer in model.layers if layer.trainable)
    print(f"Trainable layers: {trainable}/{len(model.layers)}")

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    total_epochs = EPOCHS_HEAD + EPOCHS_FINETUNE
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=total_epochs,
        initial_epoch=len(history1.epoch),
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # ── Plot ────────────────────────────────────────────────────
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(acc, label="train")
    ax1.plot(val_acc, label="val")
    ax1.axvline(
        x=EPOCHS_HEAD - 1, color="gray", linestyle="--", label="fine-tune start"
    )
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(loss, label="train")
    ax2.plot(val_loss, label="val")
    ax2.axvline(
        x=EPOCHS_HEAD - 1, color="gray", linestyle="--", label="fine-tune start"
    )
    ax2.set_title("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.savefig("training_history.png", dpi=150, bbox_inches="tight")
    print(f"\nTraining plot saved to training_history.png")
    print(f"Best model saved to {MODEL_PATH}")
    plt.show()

    return model


if __name__ == "__main__":
    print("Starting training...")
    model = train()
