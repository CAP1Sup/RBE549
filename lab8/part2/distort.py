import os

import cv2 as cv
import numpy as np
from calibrate import calibrate
from cv2.typing import MatLike

INPUT_DIR = "orig_imgs"
OUTPUT_DIR = "distorted_imgs"

# Distortion coefficients
# Radial
K1 = -0.2
K2 = 0.1
K3 = -0.01

# Tangential
P1 = 0.005
P2 = -0.003


def load_intrinsic_matrix():
    calibrate(imgs_dir=INPUT_DIR, output_file="initial_calib.npy")
    calib = np.load("initial_calib.npy", allow_pickle=True).item()
    return calib["camera_matrix"]


def distort_image(img: MatLike, K: np.ndarray, num_iters=20):
    h, w = img.shape[:2]

    # Create a pixel coordinate grid for the output (distorted) image
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))

    # Normalize to camera coordinates
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    xd: np.ndarray = (u_grid - cx) / fx
    yd: np.ndarray = (v_grid - cy) / fy

    # Iteratively solve for the undistorted coords (x, y) such that
    # distort(x, y) = (xd, yd). Initialize with the distorted coords.
    x = xd.copy()
    y = yd.copy()

    for _ in range(num_iters):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r2 * r4

        radial = 1.0 + K1 * r2 + K2 * r4 + K3 * r6
        dx = 2.0 * P1 * x * y + P2 * (r2 + 2.0 * x * x)
        dy = P1 * (r2 + 2.0 * y * y) + 2.0 * P2 * x * y

        x = (xd - dx) / radial
        y = (yd - dy) / radial

    # Map undistorted normalized coords back to pixel space for sampling
    map_x = (x * fx + cx).astype(np.float32)
    map_y = (y * fy + cy).astype(np.float32)

    # Remap: for each distorted output pixel, sample the undistorted source
    distorted = cv.remap(
        img, map_x, map_y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0
    )
    return distorted


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    input_dir = os.path.join(os.path.dirname(__file__), INPUT_DIR)
    imgs = [f for f in os.listdir(input_dir) if f.endswith(".jpg")]

    # Use the first image to build the intrinsic matrix
    img0_path = os.path.join(input_dir, imgs[0])
    sample = cv.imread(img0_path)
    h, w = sample.shape[:2]
    K = load_intrinsic_matrix()

    print(f"Intrinsic matrix K:\n{K}\n")
    print(f"Distortion coefficients:")
    print(f"  Radial:     k1={K1}, k2={K2}, k3={K3}")
    print(f"  Tangential: p1={P1}, p2={P2}\n")

    for img_name in imgs:
        img_path = os.path.join(input_dir, img_name)
        img = cv.imread(img_path)
        distorted = distort_image(img, K)

        out_name = os.path.basename(img_name)
        out_path = os.path.join(OUTPUT_DIR, out_name)
        cv.imwrite(out_path, distorted)

    print(f"Distorted {len(imgs)} images")
