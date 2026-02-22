import cv2 as cv
import numpy as np
from cv2.typing import MatLike

GOOD_MATCHES_THRESHOLD = 10


def stitch_imgs(ref_img: MatLike, img_to_warp: MatLike) -> MatLike:
    # Create the SIFT detector and FLANN matcher
    sift = cv.SIFT_create()
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict()
    flann = cv.FlannBasedMatcher(index_params, search_params)

    # Detect keypoints and compute descriptors
    ref_kp, ref_des = sift.detectAndCompute(ref_img, None)
    warp_kp, warp_des = sift.detectAndCompute(img_to_warp, None)

    # Match the descriptors
    matches = flann.knnMatch(ref_des, warp_des, k=2)

    # Apply ratio test
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    # Ensure that we have enough good matches to find a homography
    if len(good) < GOOD_MATCHES_THRESHOLD:
        print(f"Not enough matches are found - {len(good)}/{GOOD_MATCHES_THRESHOLD}")
        return None

    # Create arrays of the matched keypoints
    dst_pts = np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    src_pts = np.float32([warp_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # Find homography matrix
    M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)

    # Calculate output canvas size
    warp_h, warp_w = img_to_warp.shape[:2]
    ref_h, ref_w = ref_img.shape[:2]

    # Get corners of both images
    warp_corners = np.float32(
        [[0, 0], [0, warp_h], [warp_w, warp_h], [warp_w, 0]]
    ).reshape(-1, 1, 2)
    ref_corners = np.float32([[0, 0], [0, ref_h], [ref_w, ref_h], [ref_w, 0]]).reshape(
        -1, 1, 2
    )

    # Transform warped corners in reference's coordinate space
    warped_corners = cv.perspectiveTransform(warp_corners, M)

    # Find bounding box for both images
    all_corners = np.concatenate((warped_corners, ref_corners), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    # Shift to positive coordinates
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
    M_translated = translation @ M

    # Create panorama
    output_size = (x_max - x_min, y_max - y_min)
    result = cv.warpPerspective(img_to_warp, M_translated, output_size)
    result[-y_min : -y_min + ref_h, -x_min : -x_min + ref_w] = ref_img

    return result


def crop_panorama(panorama: MatLike) -> MatLike:
    h, w = panorama.shape[:2]
    gray = cv.cvtColor(panorama, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 1, 255, cv.THRESH_BINARY_INV)

    # Search the top half for the largest black blob
    top_half = thresh[: h // 2, :]
    top_blob = largest_blob_rect(top_half)
    top = 0
    if top_blob is not None:
        top = top_blob[3]  # bottom edge of the top blob

    # Search the bottom half for the largest black blob
    bottom_half = thresh[h // 2 :, :]
    bottom_blob = largest_blob_rect(bottom_half)
    bottom = h
    if bottom_blob is not None:
        bottom = h // 2 + bottom_blob[1]  # top edge of the bottom blob

    return panorama[top:bottom, :]


def largest_blob_rect(img: MatLike):
    contours, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv.contourArea)
    rect = cv.boundingRect(largest)

    # Return the absolute coordinates of the bounding rectangle
    return (rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3])


# Load the images
img1 = cv.imread("boston1.jpeg")
img2 = cv.imread("boston2.jpeg")

# Check if the images were loaded successfully
if img1 is None or img2 is None:
    print("Could not open or find the images.")
    exit()

# Save the stitched image
stitched_no_crop = stitch_imgs(img1, img2)
cv.imwrite("stitched_no_crop.jpg", stitched_no_crop)

# Crop the panorama to remove black borders
stitched = crop_panorama(stitched_no_crop)
cv.imwrite("stitched.jpg", stitched)
