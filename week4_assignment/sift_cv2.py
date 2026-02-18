import cv2 as cv

img = cv.imread("lenna.png")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

sift = cv.SIFT_create(
    nfeatures=0,
    contrastThreshold=0.03,
    edgeThreshold=10,
    sigma=1.6,
)
kp = sift.detect(gray, None)

# Draw the keypoints on the image as blue pluses
for point in kp:
    x, y = int(point.pt[0]), int(point.pt[1])
    size = 5  # int(point.size)

    # Draw circle around keypoint
    # cv.circle(img, (x, y), size, (255, 0, 0), 1)

    # Draw plus sign
    cv.line(img, (x - size // 2, y), (x + size // 2, y), (255, 0, 0), 1)
    cv.line(img, (x, y - size // 2), (x, y + size // 2), (255, 0, 0), 1)

# Add text to note this is a baseline SIFT implementation
cv.putText(
    img,
    "OpenCV SIFT",
    (10, 30),
    cv.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 0, 0),
    2,
    cv.LINE_AA,
)

cv.imwrite("lenna_cv2_sift.png", img)
