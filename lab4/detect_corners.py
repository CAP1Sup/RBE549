import os

import cv2 as cv
import numpy as np

PART_1_DIR = os.path.join(os.path.dirname(__file__), "part_1_imgs")
OUTPUT_DIR = "part_2_imgs"


def save_image(image, filename):
    cv.imwrite(os.path.join(OUTPUT_DIR, filename), image)


def detect_harris_corners(img):
    # Convert the image to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Apply the Harris corner detection
    dst = cv.cornerHarris(gray, blockSize=4, ksize=7, k=0.04)

    # Threshold corners for visualization
    corner_coords = np.argwhere(dst > 0.20 * dst.max())

    # Draw red pluses at corner locations
    for coord in corner_coords:
        y, x = coord[0], coord[1]
        size = 8  # Size of the plus sign
        cv.line(img, (x - size, y), (x + size, y), (0, 0, 255), 1)
        cv.line(img, (x, y - size), (x, y + size), (0, 0, 255), 1)


def detect_sift_corners(img):
    # Convert the image to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Create a SIFT detector
    sift = cv.SIFT_create(
        nfeatures=0,
        nOctaveLayers=6,
        contrastThreshold=0.15,
        edgeThreshold=7,
        sigma=1.6,
    )

    keypoints = sift.detect(gray, None)

    # Draw the keypoints on the image as green pluses with circles
    for kp in keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        size = int(kp.size)

        # Draw circle around keypoint
        cv.circle(img, (x, y), size, (0, 255, 0), 1)

        # Draw plus sign
        cv.line(img, (x - size // 2, y), (x + size // 2, y), (0, 255, 0), 1)
        cv.line(img, (x, y - size // 2), (x, y + size // 2), (0, 255, 0), 1)


if __name__ == "__main__":
    # Create the output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Delete all of the files in the output directory
    for filename in os.listdir(OUTPUT_DIR):
        file_path = os.path.join(OUTPUT_DIR, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # Find all of the images in the part 1 directory
    img_paths = [
        os.path.join(PART_1_DIR, f)
        for f in os.listdir(PART_1_DIR)
        if f.endswith(".png")
    ]

    for img_path in img_paths:
        # Load the image
        img = cv.imread(img_path)

        # Detect corners using the Harris corner detection method
        harris_path = os.path.basename(img_path).replace(".png", "_harris.png")
        harris_img = img.copy()
        detect_harris_corners(harris_img)
        save_image(harris_img, harris_path)

        # Detect corners using SIFT
        sift_path = os.path.basename(img_path).replace(".png", "_sift.png")
        sift_img = img.copy()
        detect_sift_corners(sift_img)
        save_image(sift_img, sift_path)
