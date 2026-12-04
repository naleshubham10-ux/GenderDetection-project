"""
Deep-learning model (CNN) for gender detection - complements the classical ML models.

Two options:
  --backbone custom     small CNN trained from scratch (default, no download needed)
  --backbone mobilenet  MobileNetV2 transfer learning (downloads ImageNet weights once)

Run:  python src/train_cnn.py --backbone mobilenet --epochs 15
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from config import (CLASSES, CNN_BATCH, CNN_EPOCHS, CNN_LR, CNN_SIZE, FIGURES_DIR,
                    MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE)
from dataset import build_dataset, train_test_indices

AUGMENT = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.06),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.15),
], name="augmentation")


def custom_cnn() -> keras.Model:
    inp = keras.Input((CNN_SIZE, CNN_SIZE, 3))
    x = AUGMENT(inp)
    x = layers.Rescaling(1 / 255.0)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="gender_cnn_custom")


def mobilenet_cnn() -> keras.Model:
    base = keras.applications.MobileNetV2(input_shape=(CNN_SIZE, CNN_SIZE, 3),
                                          include_top=False, weights="imagenet")
    base.trainable = False
    inp = keras.Input((CNN_SIZE, CNN_SIZE, 3))
    x = AUGMENT(inp)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="gender_cnn_mobilenetv2")


def plot_history(hist, path):
    h = hist.history
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key in zip(axes, ("accuracy", "loss")):
        ax.plot(h[key], label="train")
        ax.plot(h[f"val_{key}"], label="validation")
        ax.set_title(key.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(backbone: str = "custom", epochs: int = CNN_EPOCHS):
    tf.random.set_seed(RANDOM_STATE)
    data = build_dataset()
    tr, te, how = train_test_indices(data, TEST_SIZE, RANDOM_STATE)
    tr, va = train_test_split(tr, test_size=0.15, stratify=data["y"][tr], random_state=RANDOM_STATE)
    X, y = data["X_rgb"], data["y"].astype("float32")
    print(f"Train {len(tr)} | Val {len(va)} | Test {len(te)} | split = {how}")

    model = mobilenet_cnn() if backbone == "mobilenet" else custom_cnn()
    model.compile(optimizer=keras.optimizers.Adam(CNN_LR), loss="binary_crossentropy",
                  metrics=["accuracy"])
    ckpt = MODELS_DIR / "gender_cnn.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True),
    ]
    # balance classes if the dataset is skewed
    pos = y[tr].mean()
    class_weight = {0: 0.5 / (1 - pos), 1: 0.5 / pos}

    hist = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=epochs,
                     batch_size=CNN_BATCH, callbacks=callbacks, class_weight=class_weight, verbose=2)
    plot_history(hist, FIGURES_DIR / "cnn_training_curves.png")

    proba = model.predict(X[te], verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    yt = data["y"][te]
    metrics = {"accuracy": accuracy_score(yt, pred), "precision": precision_score(yt, pred, zero_division=0),
               "recall": recall_score(yt, pred), "f1": f1_score(yt, pred),
               "roc_auc": roc_auc_score(yt, proba)}
    print(classification_report(yt, pred, target_names=CLASSES, digits=4, zero_division=0))
    model.save(ckpt)
    with open(REPORTS_DIR / "cnn_metrics.json", "w") as f:
        json.dump({"backbone": backbone, "epochs_run": len(hist.history["loss"]),
                   "test_metrics": {k: float(v) for k, v in metrics.items()}}, f, indent=2)
    print(f"Saved {ckpt.name}")
    return model, hist, metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["custom", "mobilenet"], default="custom")
    ap.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    a = ap.parse_args()
    main(a.backbone, a.epochs)
