import cv2
import numpy as np

def ShowImage(image):
    cv2.imshow("Marker Detection", image)
    print("\nНажмите любую клавишу для закрытия окна...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(d, 0, 400)

ShowImage(marker)

pad = 100

padded_marker = cv2.copyMakeBorder(
    marker, pad, pad, pad, pad, 
    cv2.BORDER_CONSTANT, 
    value=255
)

ShowImage(padded_marker)

detector = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
corners, ids, _ = detector.detectMarkers(cv2.cvtColor(padded_marker, cv2.COLOR_GRAY2BGR))
print("ids:", ids)

output = cv2.cvtColor(padded_marker, cv2.COLOR_GRAY2BGR)
if ids is not None:
    cv2.aruco.drawDetectedMarkers(output, corners, ids)

ShowImage(output)