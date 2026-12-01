import numpy as np
import cv2

K = np.array([[2200., 0., 1296.],
              [0., 2200., 972.],
              [0., 0., 1.]])


dist = np.array([-0.10, 0.05, 0., 0., 0.])

R = np.eye(3)
t = np.array([[0.], [0.], [600.]])

obj_center = np.array([[0., 0., 0.]])

obj_corner = np.array([[250., 250., 0.]])

px, _ = cv2.projectPoints(obj_center, R, t, K, dist)
print("Центр:", px.reshape(-1, 2))

px_no_dist, _ = cv2.projectPoints(obj_corner, R, t, K, np.zeros(5))
print("Угол без дисторсии:", px_no_dist.reshape(-1, 2))

px_dist, _ = cv2.projectPoints(obj_corner, R, t, K, dist)
print("Угол с дисторсией: ", px_dist.reshape(-1, 2))