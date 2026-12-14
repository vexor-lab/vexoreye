from bisect import bisect_right
from concurrent.interpreters import create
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


@contextmanager
def frame_waiter():
    # Python 3.10 on Windows can round a 4 ms sleep up to a full 15.6 ms
    # scheduler tick. Newer Pythons use a high-resolution waitable timer.
    if sys.platform != "win32" or sys.version_info >= (3, 11):
        yield time.sleep
        return
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateWaitableTimerExW
    create.argtypes = (ct.c_void_p, ct.c_wchar_p, ct.c_uint32, ct.c_uint32)
    create.restype = ct.c_void_p
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = create(None, None, 2, 0x100002)
    if not handle:
        yield time.sleep
        return
    timer = ct.c_void_p(handle)

    def wait(seconds):
        # Relative deadlines are negative and expressed in 100-nanosecond units.
        due = ct.c_int64(-max(1, round(seconds * 10_000_000)))
        if kernel.SetWaitableTimer(timer, ct.byref(due), 0, None, None, False):
            kernel.WaitForSingleObject(timer, 0xFFFFFFFF)
        else:
            time.sleep(seconds)

    try:
        yield wait
    finally:
        kernel.CloseHandle(timer)


class ReferenceTrack:
    def __init__(self):
        Path = Path(__file__).resolve().parent / "assets" / "reference-motion.json"
        data = json.loads(Path.read_text(encoding="utf-8"))
        sample = np.asarray(data)
        self.times = sample[:, 0]
        self.poses = sample[ :, 1:]
        rates = np.diff(self.poses, axis=0) / np.diff(self.times)[:, None]
        # The final pose repeats the first. Shared endpoint speeds keep the loop
        # continuous, and zero tangents at reversals preserve each blink peak.
        left = np.vstack((rates[-1], rates))
        right = np.vstack((rates, rates[0]))
        self.tangents = np.zeros_like(self.poses)
        np.divide(2 * right, left + right, out=self.tangents, where=left * right > 0)

    def sample(self, elapsed):
        t = elapsed % self.times[-1]
        i = bisect_right(self.times, t) - 1
        span = self.times[i + 1] - self.times[1]
        u = (t - self.times[i]) / span
        delta = self.poses[i + 1] - self.poses[i]
        start = span * self.tangents[i]
        end = span * self.tangents[i + 1]
        quadratic = 3 * delta - 2 * start - end
        cubic = start + end - 2 * delta
        pose = self.poses[i] + u * (start + u * (quadratic + u * cubic))
        speed = (start + u * (2 * quadratic + 3 * u * cubic)) / span
        return pose, speed


@dataclass 
class Axis:
    value: float
    speed: float = 0.0