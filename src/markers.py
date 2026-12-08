import numpy as np

def marker_center_3d(center_xy):
    cx, cy = center_xy
    return np.array([cx, cy, 0.0], dtype=np.float64)

MARKER_SIZE = 20.0

LAYOUT = {
    0: (0.0, 50.0),
    1: (0.0, 450.0),
    2: (500.0, 100.0),
    3: (500.0, 380.0),
}

object_points = np.vstack([
    marker_center_3d(LAYOUT[mid]) for mid in sorted(LAYOUT)
])