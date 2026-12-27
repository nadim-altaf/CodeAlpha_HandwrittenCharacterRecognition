# Handwritten Character Recognition

A web app that reads a handwritten digit or letter, drawn on screen or uploaded as an image.
Built for CodeAlpha internship.

![App screenshot](screenshots/letter_A.png)

## Models
Two Convolutional Neural Networks (CNN) built with TensorFlow / Keras.

| Model | Dataset | Classes | Training images | Test accuracy |
|---|---|---|---|---|
| Digits | MNIST | 10 | 60,000 | 99.3% |
| Letters and digits | EMNIST Balanced | 47 | 112,800 | 88.1% |

EMNIST Balanced merges letters whose capital and small forms look alike (such as C and c),
so there are 47 classes. Most mistakes are between look-alikes: F and f, O and 0, L and 1,
q and 9.

## Run
Needs Python 3.12 or 3.13.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe app.py

Then open http://localhost:5000. On macOS or Linux use `.venv/bin/python`.

To train the models again: `python train.py`. To run the tests: `pytest`.

## Examples
| Digit 7 | Digit 3 | Letter M |
|---|---|---|
| ![7](screenshots/seven.png) | ![3](screenshots/three.png) | ![M](screenshots/letter_M.png) |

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
Reading whole words and sentences with a CRNN (sequence model).
