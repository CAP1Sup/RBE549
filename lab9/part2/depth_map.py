import cv2 as cv

imgL = cv.imread("aloeL.jpg", cv.IMREAD_GRAYSCALE)
imgR = cv.imread("aloeR.jpg", cv.IMREAD_GRAYSCALE)

# Compute the disparity map using StereoBM
# Use a larger number of disparities for better results
stereo = cv.StereoBM.create(numDisparities=16 * 8, blockSize=15)
disparity = stereo.compute(imgL, imgR)

# StereoBM returns fixed-point disparity (CV_16S) scaled by 16.
disparity = disparity.astype("float32") / 16.0
disparity = cv.normalize(disparity, None, 0, 255, cv.NORM_MINMAX)
disparity = disparity.astype("uint8")

cv.imwrite("disparity.jpg", disparity)
