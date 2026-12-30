"""Draw a made-up W-2 for testing: `python -m private.sample_w2 sample_w2.png`."""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont

# 000 and 00 prefixes are never issued, so these cannot be real IDs.
BOXES = [
    ("a  Employee's social security number", "000-12-3456"),
    ("b  Employer identification number (EIN)", "00-1234567"),
    ("c  Employer's name", "Example Bakery LLC"),
    ("1  Wages, tips, other compensation", "52000.00"),
    ("2  Federal income tax withheld", "5100.00"),
    ("3  Social security wages", "54000.00"),
    ("4  Social security tax withheld", "3348.00"),
    ("5  Medicare wages and tips", "54000.00"),
    ("6  Medicare tax withheld", "783.00"),
    ("17  State income tax", "1900.00"),
]


def draw() -> Image.Image:
    img = Image.new("RGB", (1400, 1000), "white")
    pen = ImageDraw.Draw(img)
    small, large = ImageFont.load_default(22), ImageFont.load_default(34)
    pen.text((40, 30), "Form W-2  Wage and Tax Statement  2025   (SAMPLE - NOT REAL)", "black", large)
    for i, (label, value) in enumerate(BOXES):
        x, y = 40 + (i % 2) * 660, 110 + (i // 2) * 165
        pen.rectangle((x, y, x + 660, y + 165), outline="black", width=2)
        pen.text((x + 14, y + 12), label, "black", small)
        pen.text((x + 14, y + 80), value, "black", large)
    return img


if __name__ == "__main__":
    draw().save(sys.argv[1] if len(sys.argv) > 1 else "sample_w2.png")