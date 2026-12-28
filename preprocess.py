"""Turns any character image into the 28x28 form the models expect."""
import numpy as np
from PIL import Image


def prepare(image):
    """image: 2D array, light strokes on a dark background. Returns 28x28 floats (0-1)."""
    image = np.asarray(image, dtype=np.float32)
    peak = image.max()
    if peak <= 0:
        return None
    image = np.where(image > 0.25 * peak, image * (255.0 / peak), 0)  # drop faint noise
    rows, cols = np.nonzero(image)
    crop = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    height, width = crop.shape
    scale = 20.0 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = Image.fromarray(crop.astype(np.uint8)).resize(size, Image.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - size[1]) // 2, (28 - size[0]) // 2
    canvas[top:top + size[1], left:left + size[0]] = np.asarray(small)
    return canvas / 255.0


def split(image):
    """Cut a line of writing into characters at the empty columns, left to right.

    Returns (character image, starts_new_word) pairs. A wide gap starts a new word.
    """
    image = np.asarray(image, dtype=np.float32)
    ink = image > 0.25 * image.max()
    rows = np.flatnonzero(ink.any(axis=1))
    height = rows[-1] - rows[0] + 1
    used = np.concatenate([[False], ink.any(axis=0), [False]])
    edges = np.flatnonzero(used[1:] != used[:-1])
    pieces, end = [], None
    for left, right in zip(edges[::2], edges[1::2]):
        if ink[:, left:right].sum() >= 0.01 * ink.sum():  # ignore stray dots
            new_word = end is not None and left - end > height
            pieces.append((image[:, left:right], bool(new_word)))
            end = right
    return pieces
