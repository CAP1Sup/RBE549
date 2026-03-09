import os

import cv2 as cv
import numpy as np

INPUT_DIR = "distorted_imgs"
OUTPUT_DIR = "undistorted_imgs"

if __name__ == "__main__":
    # Load the calibration data
    calib = np.load("calibration_data.npy", allow_pickle=True).item()
    K = calib["camera_matrix"]
    dist_coeffs = calib["distortion_coefficients"]

    # Find all images in the input directory
    input_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), INPUT_DIR)
    images = [f for f in os.listdir(input_dir) if f.lower().endswith(".jpg")]
    images.sort()

    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for img_name in images:
        img_path = os.path.join(input_dir, img_name)
        img = cv.imread(img_path)

        # Undistort the image using OpenCV's built-in function
        h, w = img.shape[:2]
        new_K, roi = cv.getOptimalNewCameraMatrix(K, dist_coeffs, (w, h), 1, (w, h))
        undistorted = cv.undistort(img, K, dist_coeffs, None, new_K)

        # Save the undistorted image
        output_path = os.path.join(OUTPUT_DIR, img_name)
        cv.imwrite(output_path, undistorted)

    print(f"Processed {len(images)} images")
