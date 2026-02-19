import cv2 as cv

# Load the images
book = cv.imread("book.jpg")
table = cv.imread("table.jpg")

# Create the detector list
detectors = [
    ("sift", cv.SIFT_create()),
    ("surf", cv.xfeatures2d.SURF_create()),
]

# FLANN parameters
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict()  # dict(checks=50)   # or pass empty dictionary

# Create the matcher list
matchers = [
    ("brute", cv.BFMatcher()),
    ("flann", cv.FlannBasedMatcher(index_params, search_params)),
]

# Loop through the detectors and matchers
for detector_name, detector in detectors:
    # Detect keypoints and compute descriptors
    kp1, des1 = detector.detectAndCompute(book, None)
    kp2, des2 = detector.detectAndCompute(table, None)

    for matcher_name, matcher in matchers:
        # Match the descriptors
        matches = matcher.knnMatch(des1, des2, k=2)

        # Apply ratio test
        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append([m])

        # Draw the matches
        annotated = cv.drawMatchesKnn(
            book,
            kp1,
            table,
            kp2,
            good,
            None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # Save the image with matches
        cv.imwrite(f"{detector_name}_{matcher_name}_matches.jpg", annotated)
