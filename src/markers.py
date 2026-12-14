import numpy as np

def marker_center_3d(center_xy):
    cx, cy = center_xy
    return np.array([cx, cy, 0.0], dtype=np.float64)

MARKER_SIZE = 20.0

LAYOUT = {
    0: (-250.0, -200.0),
    1: (-250.0, 200.0),
    2: (250.0, -150.0),
    3: (250.0, 130.0)
}

object_points = np.vstack([
    marker_center_3d(LAYOUT[mid]) for mid in sorted(LAYOUT)
])