# Handwritten Character Recognition

A web app that reads handwritten characters, numbers and short words,
drawn on screen or uploaded as an image.
Built for CodeAlpha internship.

![App screenshot](screenshots/word.png)

## Models
Two Convolutional Neural Networks (CNN) built with TensorFlow / Keras.

| Model | Dataset | Classes | Training images | Test accuracy |
|---|---|---|---|---|
| Digits | MNIST | 10 | 60,000 | 99.3% |
| Letters and digits | EMNIST Balanced | 47 | 112,800 | 89.3% |

EMNIST Balanced merges letters whose capital and small forms look alike (such as C and c),
so there are 47 classes. Most mistakes are between look-alikes: F and f, O and 0, L and 1.
The Letters mode switches off the digits, which raises accuracy on letter images from
89.1% to 92.9%.

## Features
- Three modes: digits, letters, and letters with digits
- Reads words and numbers, with spaces between words
- Draw or upload an image
- Automatic recognition, undo and copy text

## Run
Needs Python 3.12 or 3.13.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe app.py

Then open http://localhost:5000. On macOS or Linux use `.venv/bin/python`.

To train the models again: `python train.py`. To run the tests: `pytest`.

## Examples
| Number | Single letter |
|---|---|
| ![number](screenshots/number.png) | ![letter](screenshots/letter_A.png) |

## Reading words
Each connected shape is read as one character, so characters may lean over each other but
must not touch. A wide gap is read as a space. Joined handwriting is not supported.
Characters the model is unsure about are highlighted.

Photos are cleaned first to remove uneven lighting, and thin pen strokes are widened.

Tested on 500 four-digit numbers built from MNIST test images (whole number correct):

| Writing | Before | Now |
|---|---|---|
| Neatly spaced | 93.8% | 94.0% |
| Close and overlapping | 10.0% | 93.6% |
| Simulated photo on paper | 3.0% | 93.2% |

These are generated test images, not real photos.

## Project structure
| File | Purpose |
|---|---|
| `train.py` | Loads data, trains and tests the models |
| `preprocess.py` | Crops, resizes and centres each character |
| `app.py`, `templates/` | Web app |
| `models/` | Saved models |
| `results.json` | Test scores |
| `confusion_digits.png`, `confusion_characters.png` | Confusion matrices |
| `tests/` | Tests |

## Data sources
MNIST from [fgnt/mnist](https://github.com/fgnt/mnist). EMNIST (original source: NIST) from a
copy in [anandhkishan/Handwritten-Character-Recognition-using-CNN](https://github.com/anandhkishan/Handwritten-Character-Recognition-using-CNN).

## Future work
Reading joined handwriting and sentences with a CRNN (sequence model).
