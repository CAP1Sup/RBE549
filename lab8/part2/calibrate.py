import os

import cv2 as cv
import numpy as np

COLS = 9
ROWS = 6
IMGS_DIR = "distorted_imgs"


def calibrate(
    cols=9, rows=6, imgs_dir="calib_imgs", output_file="calibration_data.npy"
):
    # Create termination criteria
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    # Make arrays to store object points and image points from all the images
    objpoints = []  # 3d point in real world space
    imgpoints = []  # 2d points in image plane.

    # Find all of the calibration images
    current_dir = os.path.dirname(os.path.abspath(__file__))
    images_dir = os.path.join(current_dir, imgs_dir)
    images = [
        os.path.join(images_dir, name)
        for name in os.listdir(images_dir)
        if name.lower().endswith(".jpg")
    ]
    images.sort()

    for fname in images:
        img = cv.imread(fname)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, (cols, rows), None)

        # If found, add object points, image points (after refining them)
        if ret:
            objpoints.append(objp)

            # Refine the corner locations
            corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)

            # Draw and display the corners
            cv.drawChessboardCorners(img, (cols, rows), corners2, ret)
            cv.putText(
                img,
                os.path.basename(fname),
                (10, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv.imshow("img", img)
            cv.waitKey(2000)

    cv.destroyAllWindows()

    # Load the first image to get the image size for calibration
    img = cv.imread(images[0])
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Calibrate the camera
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    # Compute the mean re-projection error
    mean_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2) / len(imgpoints2)
        mean_error += error
        print(f"Image {i+1}: Re-projection error = {error:.4f}")
    mean_error /= len(objpoints)

    # Save the calibration matrix, distortion coefficients, and re-projection error to a NumPy file
    calibration_data = {
        "camera_matrix": mtx,
        "distortion_coefficients": dist,
        "mean_reprojection_error": mean_error,
    }
    print(f"Calibration results:")
    print(f"  Camera intrinsic matrix:\n{mtx}")
    print(f"  Distortion coefficients (k1, k2, p1, p2, k3): {dist.flatten()}")
    print(f"  Mean reprojection error: {mean_error}")
    np.save(
        os.path.join(current_dir, output_file),
        calibration_data,
    )


if __name__ == "__main__":
    calibrate(COLS, ROWS, IMGS_DIR)
