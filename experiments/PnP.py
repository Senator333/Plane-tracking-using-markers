import numpy as np
import cv2

K = np.array([[2200., 0., 1296.],      # fx, cx
              [0., 2200., 972.],       # fy, cy  
              [0., 0., 1.]])           # размер камеры 2592x1944

dist = np.array([-0.10, 0.05, 0., 0., 0.])  # дисторсия

d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
