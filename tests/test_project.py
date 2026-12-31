"""Run: pytest"""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw

from app import app
from preprocess import prepare


def data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def post(image, mode="digits"):
    return app.test_client().post("/predict", json={"mode": mode, "image": image})


def test_prepare_centres_the_character():
    image = np.zeros((100, 100))
    image[5:45, 60:70] = 255
    small = prepare(image)
    assert small.shape == (28, 28)
    rows, cols = np.nonzero(small > 0.5)
    assert abs((rows.min() + rows.max()) / 2 - 13.5) <= 1
    assert abs((cols.min() + cols.max()) / 2 - 13.5) <= 1


def test_reads_a_drawn_one():
    image = Image.new("L", (400, 400), "white")
    ImageDraw.Draw(image).line([(200, 70), (200, 330)], fill="black", width=28)
    reply = post(data_url(image))
    assert reply.status_code == 200
    assert reply.json["text"] == "1"


def test_reads_several_characters_left_to_right():
    image = Image.new("L", (800, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(150, 70), (150, 330)], fill="black", width=22)
    draw.line([(420, 90), (600, 90), (480, 330)], fill="black", width=22, joint="curve")
    assert post(data_url(image)).json["text"] == "17"


def test_wide_gap_becomes_a_space():
    image = Image.new("L", (800, 400), "white")
    draw = ImageDraw.Draw(image)
    for x in (100, 180, 650):
        draw.line([(x, 100), (x, 300)], fill="black", width=22)
    assert post(data_url(image)).json["text"] == "11 1"


def test_letters_mode_never_returns_a_digit():
    image = Image.new("L", (400, 400), "white")
    ImageDraw.Draw(image).ellipse([120, 80, 280, 320], outline="black", width=22)
    reply = post(data_url(image), "letters")
    assert not any(guess["char"].isdigit() for guess in reply.json["chars"][0]["top"])


def test_reads_characters_that_lean_over_each_other():
    image = Image.new("L", (800, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(200, 90), (400, 90), (250, 330)], fill="black", width=22, joint="curve")  # 7
    draw.line([(392, 165), (392, 340)], fill="black", width=22)  # 1 under the 7's bar
    assert post(data_url(image)).json["text"] == "71"


def test_reads_thin_writing_on_shaded_paper():
    shade = np.tile(np.linspace(230, 110, 800), (400, 1))
    image = Image.fromarray(shade.astype(np.uint8))
    ImageDraw.Draw(image).line([(600, 80), (600, 320)], fill=30, width=7)
    reply = post(data_url(image))
    assert reply.json["text"] == "1"


def test_blank_image_is_rejected():
    assert post(data_url(Image.new("L", (400, 400), "white"))).status_code == 400


def test_bad_input_is_rejected():
    assert post("not an image").status_code == 400
    assert post("data:image/png;base64,abc", "words").status_code == 400


def test_home_page():
    assert app.test_client().get("/").status_code == 200
