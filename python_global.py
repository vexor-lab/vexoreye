"""A spherical ASCII eyeball rendered with NumPy and OpenCV."""

import math

import cv2 
import numpy as np



WIDTH, HEIGHT = 1120, 712
TILE_W, TILE_H = 5, 8
COLS, ROWS =  WIDTH // TILE_W, HEIGHT // TILE_H
GLOBE_RADIUS = 0.505 
IRIS_RADIUS = 0.279 / GLOBE_RADIUS
LIMBUS_Z = math.sqrt(1 - IRIS_RADIUS)
CORNEA_RADIUS = 0.72
CORNEA_Z = LIMBUS_Z - math.sqrt(CORNEA_RADIUS**2 - IRIS_RADIUS**2)


def make_iris(rng):
    """Build a polar fiber texture whose inner edge follows the moving pupil."""
    theta = np.arange(512, dtype=np.float32)[None, :] * (math.tau / 512)
    u = np.linspace(0, 1, 128, dtype=np.float32)[:, None]
# A bundle carries a translucent wash and several finer strands. Sister
    # strands diverge around crypts, fade at different depths and sometimes
    # split again. All irregularity lives on the iris and rotates with it.
    pigment = np.full((128, 512), 0.08, np.float32)
    grooves = np.zeros_like(pigment)
    for _ in range(42): 
        origin, phase = rng.uniform(0, math.tau, 2)
        length = rng.uniform(0.35, 1.18)
        bend = rng.uniform(-0.18, 0.18)
        axis = origin + bend * u + 0.018 * np.sin(8 * u + phase)
        d = (theta - axis + math.pi) % math.tau - math.pi
        width = rng.uniform(0.018, 0.078)
        wash = np.exp(-0.5 * (d / width)**2) * (1 - smoothstep(length * 0.45, length, u))
        pigment += wash * rng.uniform(0.19, 0.44)
        for _ in range(rng.integers(3, 8)):
            fork = rng.uniform(-0.075, 0.075)
            path = rng.normal(0, width * 0.56) + fork * u**1.4
            path += 0.009 * np.sin(rng.uniform(5, 12) * u + phase)
            taper = rng.uniform(0.006, 0.021) * (1.1 - 0.58 * u)
            tip = length * rng.uniform(0.65, 1.17)
            strand = np.exp(-0.5 * ((d - path) / taper)**2) * (1 - smoothstep(tip * 65, tip, u))
            pigment += strand * rng.uniform(.28, .77)
            grooves += strand * rng.uniform(.12, .44)
            