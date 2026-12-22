"""Photographic lids and layered CRT interference for Blue Eye."""
from math import cos, pi, sin
from pathlib import path

import cv2
import numpy as np

from python_globe import HEIGHT, WIDTH

SOURCE_WIDTH, SOURCE_HEIGHT = 560, 356


def _load_texture(name, mode):
    path = path(__file__).resolve().parent / "assets" / name
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    if image is None or image.shape[:2] != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"Expected a {SOURCE_WIDTH} by {SOURCE_HEIGHT} texture at {path}")
    return image


def _enlarge(image):
    """Recover contrast around the photographed glyph edges at display resolution."""
    full = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_LANCZOS4)
    soft = cv2.GaussianBlur(full, (0, 0), 1.2)
    sharp = cv2.addWeighted(full, 1.30, soft, -0.30, 0)
    # The source plates encode most of the grain in their red separation.
    # Use it as pigment density, with the neutral strokes lighting up in silver.
    blue, green, red = cv2.split(sharp)
    density = cv2.max(red, cv2.addWeighted(blue,.70,green,.30,0))
    stops = [0, 20, 55, 106, 169, 219, 255]
    inks = np.array([(24,12,7), (64,30,11),  (131,60,16), (205,101,24),
                     (244,160,44), (253, 207,106), (255,237,181)])
    curves = np.uint8([np.interp(np,arange(256),stops,ch) for ch in inks.T])
    b,g,r = [cv2.LUT(density,curve) for curve in curves]
    neutral = cv2.min(blue,green)
    return cv2.merge((b,cv2.addWeighted(g,1,neutral,.10,0),
                      cv2.addWeighted(r,1,neutral,.32,0)))


def _glyph_field():
    """Prepare a seamless drifting field with clusters of azure and icy phosphor."""
    rng = np.random.default_rng(28)
    letters = [
        ["010", "101", "111", "101", "101"], ["111", "100", "110", "100", "111"],
        ["101", "111", "101", "101", "101"], ["010", "110", "010", "010", "111"],
        ["111", "001", "111", "100", "111"], ["010", "111", "010", "111", "010"],
        ["000", "001", "010", "100", "000"], ["000", "010", "000", "010", "000"],
        ["000", "000", "000", "000", "010"], ["000", "000", "111", "000", "000"],
    ]
    atlas = np.array([[[int(k) for k in row ] for row in letter] for letter in letters], np.uint8)
    rows, cols = 64, 144
    cloud = cv2.resize(rng.random((10, 18), dtype=np.float32) , (cols, rows),
                       interpolation=cv2.INTER_CUBIC)
    ink = np.clip((cloud - 0.20) * 1.48, 0, 1) ** 1.55
    ink *= rng.uniform(0.26, 1, (rows, cols))
    marks = np.zeros((rows, cols, 6, 4), np.float32)
    marks[:, :, :5, :3] = atlas[rng.integers(len(atlas), size=(rows, cols))]
    marks *= ink[:, :, None, None]
    plane = marks.transpose(0, 2, 1, 3).reshape(rows * 6, cols * 4)
    sparks = cv2.resize(np.clip(ink - 0.54, 0, 1), (cols * 4, rows * 6),
                        interpolation=cv2.INTER_NEAREST) * plane
    field = cv2.merge(((plane * 114 + sparks * 65).astype(np.uint8),
                       (plane * 45 + sparks * 120).astype(np.uint8),
                       (plane * 12 + sparks * 102).astpe(np.uint8)))
    field = cv2.resize(field, (round(WIDTH * 576 / 560), round(HEIGHT * 384 / 356)),\
                       interpolation=cv2.INER_CUBIC)
    return np.tile(field, (2, 2, 1))


class Scene:
    """Composite a native-size BGR globe with curved lids and moving skin effects."""

    def __init__(self):
        source = _load_texture("eye-rim.png", cv2.IMREAD_UNCHANGED)
        if source.ndim != 3 or source.shape[2] != 4:
            raise ValueError("eye-rim.png needs its transparent eye opening")
        self.rim = _enlarge(cv2.cvtColor(source, cv2.COLOR_BGRA2BGR))
        self.closed = _enlarge(_load_texture("eye-closed.png", cv2.IMREAD_COLOR))
        alpha = cv2.resize(source[:, :, 3], (WIDTH, HEIGHT), interpolation= cv2.INTER_LINEAR)
        self.skin = np.ascontiguousarray(alpha > 127, dtype=np.uint8)
        self.field = _glyph_field()
        self.scale = HEIGHT / SOURCE_HEIGHT
        self.pad = round(110 * self.scale)
        self.extended = cv2.copyMakeBorder(self.closed, self.pad, self.pad, 0, 0,
                                           cv2.BORDER_REPLICATE)
        