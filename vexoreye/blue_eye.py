from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

from python_globe import Globe, WIDTH, HEIGHT
from python_scene import Scene

TITLE = "Blue Eye"
FRAME_INTERVAL = 1 / 60
