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
The writing is split at the empty spaces between characters, and each one is read by the CNN.
A wide gap is read as a space.
Characters must not touch, so joined handwriting is not supported. Look-alikes such as O and 0
can be confused.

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
