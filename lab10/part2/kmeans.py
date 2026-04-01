import numpy as np
import cv2 as cv

# Settings
ROWS = 3
COLS = 2
Ks = [2, 3, 5, 10, 20, 40]

if ROWS * COLS != len(Ks):
    raise ValueError("ROWS * COLS must be equal to the number of K values")

img = cv.imread("nature.png")
Z = img.reshape((-1, 3))

# convert to np.float32
Z = np.float32(Z)

output = np.zeros(
    (img.shape[0] * ROWS, img.shape[1] * COLS, img.shape[2]), dtype=np.uint8
)

for i, K in enumerate(Ks):
    print(f"Applying k-means with K={K}...")

    # define criteria, number of clusters(K) and apply kmeans()
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.01)
    ret, label, center = cv.kmeans(Z, K, None, criteria, 10, cv.KMEANS_RANDOM_CENTERS)

    # Now convert back into uint8, and make original image
    center = np.uint8(center)
    res = center[label.flatten()]
    final = res.reshape((img.shape))

    # Write the K value on the image
    cv.putText(
        final,
        f"K={K}",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    # Write the result to the output image
    row = i // COLS
    col = i % COLS
    output[
        row * img.shape[0] : (row + 1) * img.shape[0],
        col * img.shape[1] : (col + 1) * img.shape[1],
    ] = final

cv.imwrite("kmeans_output.png", output)
