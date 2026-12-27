"""Train CNNs on MNIST (digits) and EMNIST Balanced (digits and letters).

Run: python train.py
"""
import gzip
import json
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from preprocess import prepare

HERE = Path(__file__).parent
DATA = HERE / "data"
MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
# Copy of the official EMNIST Balanced files (original source: NIST)
EMNIST_URL = ("https://raw.githubusercontent.com/anandhkishan/"
              "Handwritten-Character-Recognition-using-CNN/master/emnist_data/")


def read_idx(name, url):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print("Downloading", name)
        urllib.request.urlretrieve(url, path)
    raw = gzip.open(path).read()
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * raw[3]).reshape(dims)


def load(dataset):
    """Returns (train images, train labels), (test images, test labels), class names."""
    parts = []
    for split in ["train", "test"]:
        if dataset == "digits":
            prefix = "train" if split == "train" else "t10k"
            names = [f"{prefix}-images-idx3-ubyte.gz", f"{prefix}-labels-idx1-ubyte.gz"]
            x, y = [read_idx("mnist-" + n, MNIST_URL + n) for n in names]
        else:
            names = [f"emnist-balanced-{split}-images-idx3-ubyte.gz",
                     f"emnist-balanced-{split}-labels-idx1-ubyte.gz"]
            x, y = [read_idx(n, EMNIST_URL + n) for n in names]
            x = x.transpose(0, 2, 1)  # EMNIST images are stored sideways
        x = np.stack([prepare(image) for image in x])[..., None]
        parts.append((x, y.copy()))
    if dataset == "digits":
        classes = list("0123456789")
    else:
        mapping = "emnist-balanced-mapping.txt"
        if not (DATA / mapping).exists():
            urllib.request.urlretrieve(EMNIST_URL + mapping, DATA / mapping)
        classes = [chr(int(line.split()[1]))
                   for line in (DATA / mapping).read_text().splitlines()]
    return parts[0], parts[1], classes


def build_model(n_classes):
    return keras.Sequential([
        keras.Input((28, 28, 1)),
        # small random changes, used only while training
        layers.RandomRotation(0.03, fill_mode="constant"),
        layers.RandomTranslation(0.07, 0.07, fill_mode="constant"),
        layers.RandomZoom(0.08, fill_mode="constant"),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ])


def main():
    keras.utils.set_random_seed(42)
    results = {}
    (HERE / "models").mkdir(exist_ok=True)
    for dataset, epochs in [("digits", 12), ("characters", 15)]:
        (x, y), (x_test, y_test), classes = load(dataset)
        # hold out 10% of the training data to watch progress; test data stays unseen
        order = np.random.permutation(len(x))
        cut = len(x) // 10
        val, fit = order[:cut], order[cut:]
        model = build_model(len(classes))
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        model.fit(x[fit], y[fit], validation_data=(x[val], y[val]), epochs=epochs,
                  batch_size=128, verbose=2, callbacks=[
                      keras.callbacks.ReduceLROnPlateau(patience=1, factor=0.4),
                      keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        prob = model.predict(x_test, batch_size=512, verbose=0)
        pred = prob.argmax(1)
        matrix = np.zeros((len(classes), len(classes)), int)
        np.add.at(matrix, (y_test, pred), 1)
        pairs = matrix.copy()
        np.fill_diagonal(pairs, 0)
        worst = np.dstack(np.unravel_index(np.argsort(pairs, axis=None)[::-1][:5],
                                           pairs.shape))[0]
        results[dataset] = {
            "accuracy": float((pred == y_test).mean()),
            "top3_accuracy": float((np.argsort(prob, 1)[:, -3:] == y_test[:, None])
                                   .any(1).mean()),
            "train_images": len(x), "test_images": len(x_test),
            "classes": classes,
            "most_confused": [[classes[a], classes[b], int(matrix[a, b])] for a, b in worst],
        }
        model.save(HERE / "models" / f"{dataset}.keras")
        size = 6 if dataset == "digits" else 13
        fig, ax = plt.subplots(figsize=(size, size))
        ax.imshow(matrix / matrix.sum(1, keepdims=True), cmap="Blues")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion matrix: {dataset}")
        fig.tight_layout()
        fig.savefig(HERE / f"confusion_{dataset}.png", dpi=110)
        plt.close(fig)
        print(dataset, "test accuracy:", round(results[dataset]["accuracy"], 4))
    (HERE / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
