import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

# Load the images in grayscale
left = cv.imread("globe_left.jpg", cv.IMREAD_GRAYSCALE)
center = cv.imread("globe_center.jpg", cv.IMREAD_GRAYSCALE)
right = cv.imread("globe_right.jpg", cv.IMREAD_GRAYSCALE)


def drawlines(img1, img2, lines, pts1, pts2):
    """img1 - image on which we draw the epilines for the points in img2
    lines - corresponding epilines"""
    r, c = img1.shape
    img1 = cv.cvtColor(img1, cv.COLOR_GRAY2BGR)
    img2 = cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    for r, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[2] / r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
        img1 = cv.line(img1, (x0, y0), (x1, y1), color, 1)
        img1 = cv.circle(img1, tuple(np.int32(pt1)), 5, color, -1)
        img2 = cv.circle(img2, tuple(np.int32(pt2)), 5, color, -1)
    return img1, img2


def generate_epipolar_lines(img1, img2):
    # Equalize the histograms to improve contrast and keypoint detection
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img1_eq = clahe.apply(img1)
    img2_eq = clahe.apply(img2)

    # Encourage more (and broader) keypoints
    sift = cv.SIFT_create(contrastThreshold=0.01, edgeThreshold=10, sigma=1.0)
    kp1, des1 = sift.detectAndCompute(img1_eq, None)
    kp2, des2 = sift.detectAndCompute(img2_eq, None)

    # Match descriptors using KNN and apply Lowe's ratio test
    bf = cv.BFMatcher(cv.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)

    ratio_matches = []
    ratio = 0.8
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            ratio_matches.append(m)

    # Sort matches by distance (best matches first)
    # Required for the spacial bucketing strategy
    ratio_matches = sorted(ratio_matches, key=lambda m: m.distance)

    # Enforce spatial spread: take the best matches per grid cell
    H, W = img1.shape
    gx, gy, per_cell = 6, 4, 12
    buckets = [[[] for _ in range(gx)] for _ in range(gy)]
    selected = []

    for m in ratio_matches:
        x1, y1 = kp1[m.queryIdx].pt
        cx = min(gx - 1, int(x1 / W * gx))
        cy = min(gy - 1, int(y1 / H * gy))
        cell = buckets[cy][cx]
        if len(cell) < per_cell:
            cell.append(m)
            selected.append(m)

    # Extract the coordinates of the selected keypoints
    pts1 = np.float32([kp1[m.queryIdx].pt for m in selected])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in selected])

    F, mask = cv.findFundamentalMat(
        pts1, pts2, cv.FM_RANSAC, ransacReprojThreshold=12, confidence=0.99
    )

    # Only select inlier points
    inlier_mask = mask.ravel() == 1
    pts1 = pts1[inlier_mask]
    pts2 = pts2[inlier_mask]

    inlier_ratio = float(np.mean(inlier_mask))
    print(
        f"ratio_matches={len(ratio_matches)} selected={len(selected)} "
        f"inliers={int(np.sum(inlier_mask))}/{len(inlier_mask)} ({inlier_ratio:.2%}) "
    )

    # Find epilines corresponding to points in right image (second image) and
    # drawing its lines on left image
    lines1 = cv.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F)
    lines1 = lines1.reshape(-1, 3)
    img5, img6 = drawlines(img1, img2, lines1, pts1, pts2)

    # Find epilines corresponding to points in left image (first image) and
    # drawing its lines on right image
    lines2 = cv.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)
    img3, img4 = drawlines(img2, img1, lines2, pts2, pts1)

    return img5, img3


# Left and Center
fig = plt.figure(figsize=(15, 8))
fig.suptitle("Epipolar Geometry - Left and Center", fontsize=16)
lc_center, lc_left = generate_epipolar_lines(center, left)
plt.subplot(121)
plt.imshow(lc_left)
plt.title("Left Image with Epilines")
plt.subplot(122)
plt.imshow(lc_center)
plt.title("Center Image with Epilines")
plt.savefig("left_center_epipolar.png")

# Center and Right
fig.suptitle("Epipolar Geometry - Center and Right", fontsize=16)
cr_center, cr_right = generate_epipolar_lines(center, right)
plt.subplot(121)
plt.imshow(cr_center)
plt.title("Center Image with Epilines")
plt.subplot(122)
plt.imshow(cr_right)
plt.title("Right Image with Epilines")
plt.savefig("center_right_epipolar.png")
