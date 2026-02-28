import cv2 as cv
import numpy as np

# Load the images with different exposures
low_exposure = cv.imread("./src_imgs/low_exposure.JPG")
medium_exposure = cv.imread("./src_imgs/medium_exposure.JPG")
high_exposure = cv.imread("./src_imgs/high_exposure.JPG")

# Organize the images into a list
img_list = [low_exposure, medium_exposure, high_exposure]

# Merge the images using Mertens' method
merge_mertens = cv.createMergeMertens()
result = merge_mertens.process(img_list)

# Convert the result to 8-bit format and save it
result_8bit = np.clip(result * 255, 0, 255).astype("uint8")
cv.imwrite("hdr_result.jpg", result_8bit)
