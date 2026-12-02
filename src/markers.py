import numpy as np

def marker_corners_3d(center_xy, size):
    cx, cy = center_xy
    h = size / 2.0
    return np.array([
        [cx - h, cy - h, 0.0],
        [cx + h, cy - h, 0.0],
        [cx + h, cy + h, 0.0],
        [cx - h, cy + h, 0.0]], dtype=np.float64)

MARKER_SIZE = 50.0

LAYOUT = {0: (-150.0, -150.0),
          1: ( 150.0, -150.0),
          2: ( 150.0,  150.0),
          3: (-150.0,  150.0)}

object_points = np.vstack([marker_corners_3d(LAYOUT[mid], MARKER_SIZE) for mid in sorted(LAYOUT)]) 