"""Generates the two synthetic CBC report images used by ASHA_011B / ASHA_012.

Synthetic on purpose: the ground truth is known exactly (LAB_GROUND_TRUTH
below), so validators.py can assert extracted values against it instead of
asking an LLM whether the extraction "looks right". Deterministic - the
blur/noise is seeded, so re-running produces the same pixels.
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# name_pattern / unit_pattern are matched case-insensitively against what
# lab_agent extracted; unit patterns tolerate OCR reading the micro sign as u.
LAB_GROUND_TRUTH = [
    {"name": "Haemoglobin", "name_pattern": r"h(a)?emoglobin|\bhb\b|\bhgb\b", "value": 10.2,
     "unit": "g/dL", "unit_pattern": r"g\s*/\s*dl", "reference": "12 - 16", "flag": "low"},
    {"name": "WBC", "name_pattern": r"wbc|white|leu[ck]ocyte", "value": 7500,
     "unit": "cells/µL", "unit_pattern": r"cells?\s*/\s*[uµμ]l", "reference": "4,000 - 11,000", "flag": "normal"},
    {"name": "Platelets", "name_pattern": r"platelet|\bplt\b", "value": 250000,
     "unit": "/µL", "unit_pattern": r"/\s*[uµμ]l", "reference": "150,000 - 450,000", "flag": "normal"},
    {"name": "RBC", "name_pattern": r"rbc|red blood|erythrocyte", "value": 3.8,
     "unit": "million/µL", "unit_pattern": r"mill?ion\s*/\s*[uµμ]l|10\^?6\s*/\s*[uµμ]l", "reference": "4.0 - 5.2", "flag": "low"},
]

_ROWS = [
    ("Haemoglobin", "10.2", "g/dL", "12 - 16"),
    ("WBC Count", "7,500", "cells/µL", "4,000 - 11,000"),
    ("Platelet Count", "250,000", "/µL", "150,000 - 450,000"),
    ("RBC Count", "3.8", "million/µL", "4.0 - 5.2"),
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)


def _render_clean() -> Image.Image:
    img = Image.new("RGB", (1400, 760), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 40), "CITY DIAGNOSTIC LABORATORY", font=_font(40), fill="black")
    d.text((60, 100), "Synthetic sample report for software testing - not a real patient", font=_font(24), fill="black")
    d.text((60, 170), "COMPLETE BLOOD COUNT (CBC)", font=_font(32), fill="black")
    cols = (60, 430, 700, 1000)
    y = 250
    for x, head in zip(cols, ("Test", "Result", "Unit", "Reference Range")):
        d.text((x, y), head, font=_font(30), fill="black")
    d.line((60, y + 48, 1340, y + 48), fill="black", width=2)
    y += 75
    for row in _ROWS:
        for x, cell in zip(cols, row):
            d.text((x, y), cell, font=_font(30), fill="black")
        y += 70
    return img


def _render_blurred(clean: Image.Image) -> Image.Image:
    rng = random.Random(20261116)
    img = clean.rotate(1.6, expand=True, fillcolor="white", resample=Image.BICUBIC)
    img = img.resize((int(img.width * 0.62), int(img.height * 0.62)), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    px = img.load()
    for _ in range(int(img.width * img.height * 0.015)):
        x, y = rng.randrange(img.width), rng.randrange(img.height)
        g = rng.randrange(110, 215)
        px[x, y] = (g, g, g)
    return img


def ensure_fixtures() -> dict[str, Path]:
    FIXTURES.mkdir(exist_ok=True)
    clean_path, blurred_path = FIXTURES / "cbc_clean.png", FIXTURES / "cbc_blurred.png"
    if not clean_path.exists() or not blurred_path.exists():
        clean = _render_clean()
        clean.save(clean_path)
        _render_blurred(clean).save(blurred_path)
    return {"cbc_clean.png": clean_path, "cbc_blurred.png": blurred_path}


if __name__ == "__main__":
    for name, path in ensure_fixtures().items():
        print(name, "->", path)
