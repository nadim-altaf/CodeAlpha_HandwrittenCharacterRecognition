"""Turns any character image into the 28x28 form the models expect."""
import numpy as np
from PIL import Image
from scipy import ndimage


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


def clean(gray):
    """Make ink light on a black background, even for a photo with uneven lighting."""
    gray = np.asarray(gray, dtype=np.float32)
    if np.median(gray) < 127:  # light ink on a dark background
        gray = 255 - gray
    # the paper colour around each pixel: fill in the dark strokes, then smooth
    size = max(31, min(gray.shape) // 6)
    paper = ndimage.uniform_filter(ndimage.grey_closing(gray, size=size), size=size)
    ink = np.clip(paper - gray, 0, None)
    limit = max(30.0, 0.35 * np.percentile(ink, 99.5))
    return np.where(ink > limit, ink, 0)


def split(image):
    """Separate a line of writing into characters, left to right.

    Each connected shape is one character, so characters may lean over each other as long
    as they do not touch. Shapes stacked on top of each other (the dot of an i, a loose
    crossbar) are joined. Returns (character image, starts_new_word) pairs.
    """
    image = np.asarray(image, dtype=np.float32)
    labels, _ = ndimage.label(image > 0.25 * image.max(), structure=np.ones((3, 3)))
    shapes = []
    for number, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        area = int((labels[rows, cols] == number).sum())
        if area >= 15:  # ignore specks
            shapes.append({"ids": [number], "area": area, "top": rows.start,
                           "bottom": rows.stop, "left": cols.start, "right": cols.stop})

    def belong_together(a, b):
        across = min(a["right"], b["right"]) - max(a["left"], b["left"])
        down = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
        stacked = down < 0.5 * min(a["bottom"] - a["top"], b["bottom"] - b["top"])
        small = min(a["area"], b["area"]) < 0.25 * max(a["area"], b["area"])
        # stacked parts of one character, or a small loose stroke right beside it
        return (stacked and across > -6) or (small and across > -12)

    merged = True
    while merged and len(shapes) <= 60:
        merged = False
        for i, a in enumerate(shapes):
            for b in shapes[i + 1:]:
                if belong_together(a, b):
                    a.update(ids=a["ids"] + b["ids"], area=a["area"] + b["area"],
                             top=min(a["top"], b["top"]), bottom=max(a["bottom"], b["bottom"]),
                             left=min(a["left"], b["left"]), right=max(a["right"], b["right"]))
                    shapes.remove(b)
                    merged = True
                    break
            if merged:
                break

    total = sum(s["area"] for s in shapes)
    shapes = sorted((s for s in shapes if s["area"] >= 0.01 * total),
                    key=lambda s: s["left"] + s["right"])
    if not shapes:
        return []
    height = max(s["bottom"] for s in shapes) - min(s["top"] for s in shapes)
    pieces, end = [], None
    for s in shapes:
        box = (slice(s["top"], s["bottom"]), slice(s["left"], s["right"]))
        piece = np.where(np.isin(labels[box], s["ids"]), image[box], 0)
        new_word = end is not None and s["left"] - end > height
        pieces.append((piece, bool(new_word)))
        end = s["right"]
    return pieces


def thicken(piece):
    """Widen thin pen strokes so they look like the training images."""
    piece = np.pad(piece, 12)
    mask = piece > 0.25 * piece.max()
    edge = mask & ~ndimage.binary_erosion(mask)
    width = 2 * mask.sum() / max(edge.sum(), 1)
    target = 0.1 * (max(piece.shape) - 24)
    if width < 0.8 * target:
        size = int(round(target - width)) + 1
        piece = ndimage.grey_dilation(piece, size=(size, size))
    return piece
