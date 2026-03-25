import math

import cv2 as cv
import numpy as np


def draw(img, corners, imgpts):
    imgpts = np.int32(imgpts).reshape(-1, 2)

    # Draw the base of the pyramid in green color
    img = cv.drawContours(img, [imgpts[:3]], -1, (0, 255, 0), -3)

    # Draw pillars in blue color
    for i in range(3):
        img = cv.line(img, tuple(imgpts[i]), tuple(imgpts[-1]), (255, 0, 0), 3)

    return img


# Load the camera calibration parameters
calib = np.load("initial_calib.npy", allow_pickle=True).item()
mtx = calib["camera_matrix"]
dist = calib["distortion_coefficients"]

# Find the corners of the source image
img = cv.imread("source.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
ret, corners = cv.findChessboardCorners(gray, (9, 6), None)

if not ret:
    print("Chessboard corners not found.")
    exit(1)

# Refine corners
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

# Find the rotation and translation vectors
objp = np.zeros((6 * 9, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
ret, rvecs, tvecs = cv.solvePnP(objp, corners2, mtx, dist)

# Project 3D points to image plane
size = 3
pyramid_corners = np.float32(
    [
        [0, 0, 0],
        [0, size, 0],
        [size * math.sqrt(3) / 2, size / 2, 0],
        [size * math.sqrt(3) / 4, size / 2, -size / 2],
    ]
)
imgpts, jac = cv.projectPoints(pyramid_corners, rvecs, tvecs, mtx, dist)

# Draw the projected points on the image
img = draw(img, corners2, imgpts)

# Display and save the result
cv.imshow("img", img)
cv.imwrite("triangular.jpg", img)
