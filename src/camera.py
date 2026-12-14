import numpy as np
import cv2

K = np.array([[2200., 0., 1296.],
              [0., 2200., 972.],
              [0., 0., 1.]])

FX = K[0][0]
FY = K[1][1]
CX = K[0][2]
CY = K[1][2]

DIST = np.array([-0.10, 0.05, 0., 0., 0.])

W, H = 2592.0, 1944.0

def euler_to_rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(roll), -np.sin(roll)],
                   [0, np.sin(roll), np.cos(roll)]])

    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                   [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]])

    Rz= np.array([[np.cos(yaw), -np.sin(yaw), 0],
                  [np.sin(yaw), np.cos(yaw), 0],
                  [0, 0, 1]])

    R = Rz @ Ry @ Rx
    return R