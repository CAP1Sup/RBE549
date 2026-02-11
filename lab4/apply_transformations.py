import os

import cv2
import numpy as np

OUTPUT_DIR = "part_1_imgs"


def save_image(image, filename):
    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), image)


if __name__ == "__main__":
    # Create the output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Delete all of the files in the output directory
    for filename in os.listdir(OUTPUT_DIR):
        file_path = os.path.join(OUTPUT_DIR, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # Load the image
    image = cv2.imread("UnityHall.png")

    # Save the original for reference
    save_image(image, "original.png")

    # Apply rotation by 10 degrees
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, 10, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))
    save_image(rotated, "rotated.png")

    # Scale up image by 20%
    scaled_up = cv2.resize(image, None, fx=1.2, fy=1.2)
    save_image(scaled_up, "scaled_up.png")

    # Scale down image by 20%
    scaled_down = cv2.resize(image, None, fx=0.8, fy=0.8)
    save_image(scaled_down, "scaled_down.png")

    # Apply affine transformation
    pts1 = np.float32([[0, 0], [w, 0], [0, h]])
    pts2 = np.float32([[0, h / 5], [w, 0], [0, h]])
    M = cv2.getAffineTransform(pts1, pts2)
    affine_transformed = cv2.warpAffine(image, M, (w, h))
    save_image(affine_transformed, "affine.png")

    # Apply perspective transformation
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    pts2 = np.float32([[0, h / 10], [w, 0], [0, h * 4 / 5], [w * 9 / 10, h]])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    perspective_transformed = cv2.warpPerspective(image, M, (w, h))
    save_image(perspective_transformed, "perspective.png")
