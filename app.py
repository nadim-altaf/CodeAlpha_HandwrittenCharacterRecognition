"""Web app. Run: python app.py, then open http://localhost:5000"""
import base64
import binascii
import io
import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

from preprocess import prepare, split

HERE = Path(__file__).parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
RESULTS = json.loads((HERE / "results.json").read_text())
MODELS = {name: keras.models.load_model(HERE / "models" / f"{name}.keras")
          for name in RESULTS}


# "letters" uses the 47-class model with the ten digits switched off
MODES = {"digits": "digits", "letters": "characters", "characters": "characters"}


def read_image(data_url):
    """Returns a grayscale array with light strokes on a dark background."""
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    image = Image.open(io.BytesIO(raw)).convert("RGBA")
    image.thumbnail((1200, 600))
    flat = Image.new("RGBA", image.size, "white")
    flat.alpha_composite(image)
    pixels = np.asarray(flat.convert("L"), dtype=np.float32)
    if np.median(pixels) > 127:  # dark ink on light paper
        pixels = 255 - pixels
    pixels = np.clip(pixels - np.median(pixels), 0, None)  # remove the background
    return pixels


@app.get("/")
def home():
    return render_template("index.html", results=RESULTS)


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    mode = body.get("mode")
    if mode not in MODES:
        return jsonify(error="Unknown mode."), 400
    try:
        pixels = read_image(body["image"])
    except (KeyError, IndexError, AttributeError, ValueError, binascii.Error,
            UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error="Could not read that image."), 400
    pieces = split(pixels) if pixels.max() > 40 else []
    if not pieces:
        return jsonify(error="Nothing to read. Write something first."), 400
    if len(pieces) > 12:
        return jsonify(error="Please write at most 12 characters."), 400
    batch = np.stack([prepare(piece) for piece, _ in pieces])[..., None]
    name = MODES[mode]
    probs = MODELS[name](batch, training=False).numpy()
    classes = RESULTS[name]["classes"]
    if mode == "letters":
        probs = probs * np.array([not c.isdigit() for c in classes])
        probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    chars = []
    for small, prob, (_, new_word) in zip(batch[..., 0], probs, pieces):
        seen = io.BytesIO()
        Image.fromarray((small * 255).astype(np.uint8)).save(seen, "PNG")
        chars.append({
            "new_word": new_word,
            "top": [{"char": classes[i], "confidence": float(prob[i])}
                    for i in np.argsort(prob)[::-1][:3]],
            "seen": "data:image/png;base64," + base64.b64encode(seen.getvalue()).decode()})
    text = "".join((" " if c["new_word"] else "") + c["top"][0]["char"] for c in chars)
    return jsonify(text=text, chars=chars)


if __name__ == "__main__":
    app.run(port=5000)
