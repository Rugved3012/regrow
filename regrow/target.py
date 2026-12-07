"""The target pattern: an original gecko drawn with code, so there is no copyrighted artwork.

The gecko is drawn large (400x400) and then shrunk to SIZE x SIZE with antialiasing,
which gives soft edges that the cells can learn more easily than hard pixel steps.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

SIZE = 40  # the target is SIZE x SIZE pixels
PAD = 8    # empty border around it, so the pattern has room to grow and to overgrow
GRID = SIZE + 2 * PAD

BODY = (64, 178, 96, 255)
DARK = (30, 110, 60, 255)
BELLY = (236, 210, 90, 255)
EYE = (20, 24, 28, 255)


def _thick_curve(draw: ImageDraw.ImageDraw, pts, w0: float, w1: float, colour) -> None:
    """Draw a tapered line through pts, width going from w0 to w1."""
    n = len(pts)
    for i, (x, y) in enumerate(pts):
        w = w0 + (w1 - w0) * i / max(n - 1, 1)
        draw.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=colour)


def draw_gecko(px: int = 400) -> Image.Image:
    s = px / 400
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def S(*v):
        return [c * s for c in v]

    # Tail: an S-shaped curve that tapers to a point.
    tail = []
    for i in range(60):
        t = i / 59
        x = 200 + 70 * math.sin(t * math.pi * 1.1) - 10 * t
        y = 280 + 105 * t
        tail.append((x * s, y * s))
    _thick_curve(d, tail, 46 * s, 8 * s, BODY)

    # Legs: two segments each, with a round foot and three toes.
    legs = [
        ((165, 175), (120, 150), (95, 120)),
        ((235, 175), (280, 150), (305, 120)),
        ((170, 255), (125, 280), (100, 315)),
        ((230, 255), (275, 280), (300, 315)),
    ]
    for a, b, c in legs:
        _thick_curve(d, [((a[0] + (b[0] - a[0]) * t) * s, (a[1] + (b[1] - a[1]) * t) * s) for t in np.linspace(0, 1, 12)], 30 * s, 22 * s, BODY)
        _thick_curve(d, [((b[0] + (c[0] - b[0]) * t) * s, (b[1] + (c[1] - b[1]) * t) * s) for t in np.linspace(0, 1, 12)], 22 * s, 18 * s, BODY)
        dx, dy = c[0] - b[0], c[1] - b[1]
        ang = math.atan2(dy, dx)
        for k in (-0.7, 0, 0.7):
            tx = c[0] + 26 * math.cos(ang + k)
            ty = c[1] + 26 * math.sin(ang + k)
            _thick_curve(d, [((c[0] + (tx - c[0]) * t) * s, (c[1] + (ty - c[1]) * t) * s) for t in np.linspace(0, 1, 8)], 12 * s, 9 * s, DARK)

    # Body and head.
    d.ellipse(S(150, 140, 250, 300), fill=BODY)
    d.ellipse(S(165, 55, 235, 150), fill=BODY)
    # Belly stripe and back spots.
    d.ellipse(S(182, 160, 218, 285), fill=BELLY)
    for (x, y, r) in [(170, 190, 9), (230, 205, 9), (175, 245, 8), (226, 262, 8), (200, 120, 7)]:
        d.ellipse(S(x - r, y - r, x + r, y + r), fill=DARK)
    # Eyes.
    for x in (180, 220):
        d.ellipse(S(x - 11, 72, x + 11, 94), fill=EYE)
    return img


def load_target() -> np.ndarray:
    """Return the target as float32 RGBA in [0, 1], premultiplied by alpha, shape (4, GRID, GRID)."""
    img = draw_gecko().resize((SIZE, SIZE), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]  # premultiplied alpha, as in the original NCA paper
    a = np.pad(a, ((PAD, PAD), (PAD, PAD), (0, 0)))
    return a.transpose(2, 0, 1).copy()


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "target.png"
    draw_gecko().resize((SIZE * 8, SIZE * 8), Image.LANCZOS).save(out)
    print("saved", out)
