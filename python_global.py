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
    
