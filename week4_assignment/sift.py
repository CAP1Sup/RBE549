from math import log2, sqrt

import cv2 as cv
import numpy as np

# Constants matching OpenCV's SIFT implementation
SIFT_IMG_BORDER = 5
SIFT_MAX_INTERP_STEPS = 5


def sift_build_dog_pyramid(img, sigma0, octaves, scales):
    # Use floats to preserve negatives during DoG
    if img.dtype != np.float32:
        img = img.astype(np.float32)

    # Start by doubling the image size
    img = cv.resize(img, (0, 0), fx=2, fy=2, interpolation=cv.INTER_LINEAR)

    dog_pyramid = [[] for _ in range(octaves)]

    # Number of Gaussian images per octave is (s + 3)
    num_gaussians = scales + 3
    k = 2 ** (1 / scales)

    for oct in range(octaves):
        gaussian_images = []

        # Start each octave from a base image
        # The input is assumed to have camera blur sigma=0.5, which becomes
        # 1.0 after 2x upsampling. Only octave 0 needs additional blur.
        if oct == 0:
            sigma_nominal = 1.0  # assumed blur after 2x upsampling
            sigma_diff_init = sqrt(max(sigma0**2 - sigma_nominal**2, 0.01))
            base = cv.GaussianBlur(
                img, (0, 0), sigmaX=sigma_diff_init, sigmaY=sigma_diff_init
            )
        else:
            base = img
        gaussian_images.append(base)

        # Build Gaussian pyramid by incremental sigmas
        for level in range(1, num_gaussians):
            sigma_prev = sigma0 * (k ** (level - 1))
            sigma_total = sigma0 * (k**level)
            sigma_diff = sqrt(max(sigma_total**2 - sigma_prev**2, 0.0))
            blurred = cv.GaussianBlur(
                gaussian_images[-1], (0, 0), sigmaX=sigma_diff, sigmaY=sigma_diff
            )
            gaussian_images.append(blurred)

        # Compute Difference of Gaussian (DoG) images for this octave
        for level in range(1, len(gaussian_images)):
            dog = gaussian_images[level] - gaussian_images[level - 1]
            dog_pyramid[oct].append(dog)

        # Downsample from the middle Gaussian level to start the next octave
        next_base = gaussian_images[scales]
        img = cv.resize(
            next_base, (0, 0), fx=0.5, fy=0.5, interpolation=cv.INTER_NEAREST
        )

    return dog_pyramid


def is_local_extrema(patch):
    # Ensure that the patch is in float32
    patch = patch.astype(np.float32, copy=False)
    center_value = patch[1, 1, 1]

    # Compare against all 26 neighbors in the 3x3x3 cube.
    neighbors = patch.copy()
    neighbors[1, 1, 1] = -np.inf  # Exclude center from max test
    is_max = center_value > neighbors.max()
    if is_max:
        return True  # Speeds up by skipping the min test if it's already a max

    neighbors[1, 1, 1] = np.inf  # Exclude center from min test
    return (
        center_value < neighbors.min()
    )  # If the center isn't a min, it's not an extrema


def sift_extrema_detection(dog_pyramid):
    # Detect local extrema in the DoG pyramid.
    extrema = []
    for oct in range(len(dog_pyramid)):  # Octaves
        for scale in range(1, len(dog_pyramid[oct]) - 1):
            h, w = dog_pyramid[oct][scale].shape
            for y in range(SIFT_IMG_BORDER, h - SIFT_IMG_BORDER):
                for x in range(SIFT_IMG_BORDER, w - SIFT_IMG_BORDER):
                    # Form all of the important values into a 3x3x3 patch for easy comparison
                    patch = np.stack(
                        [
                            dog_pyramid[oct][scale - 1][y - 1 : y + 2, x - 1 : x + 2],
                            dog_pyramid[oct][scale][y - 1 : y + 2, x - 1 : x + 2],
                            dog_pyramid[oct][scale + 1][y - 1 : y + 2, x - 1 : x + 2],
                        ],
                        axis=0,
                    )
                    if is_local_extrema(patch):
                        extrema.append((oct, scale, x, y))

    return extrema


def sift_refine_extrema(dog_pyramid, dog_local_extrema):
    # Refine extrema via 3D quadratic interpolation over (x, y, sigma)
    # using iterative Taylor expansion (from section 4 of SIFT paper).
    refined_extrema = []

    for oct, scale, x, y in dog_local_extrema:
        s = scale
        xi, yi = x, y
        converged = False
        offset = None
        g = None

        for step in range(SIFT_MAX_INTERP_STEPS):
            # Check to make sure we haven't left the boundaries of the DoG pyramid
            if (
                s < 1
                or s >= len(dog_pyramid[oct]) - 1
                or xi < SIFT_IMG_BORDER
                or yi < SIFT_IMG_BORDER
                or xi >= dog_pyramid[oct][s].shape[1] - SIFT_IMG_BORDER
                or yi >= dog_pyramid[oct][s].shape[0] - SIFT_IMG_BORDER
            ):
                break

            dog_below = dog_pyramid[oct][s - 1]
            dog_curr = dog_pyramid[oct][s]
            dog_above = dog_pyramid[oct][s + 1]
            val = dog_curr[yi, xi]

            # 3D gradient (dD/dx, dD/dy, dD/ds)
            dx = (dog_curr[yi, xi + 1] - dog_curr[yi, xi - 1]) / 2.0
            dy = (dog_curr[yi + 1, xi] - dog_curr[yi - 1, xi]) / 2.0
            ds = (dog_above[yi, xi] - dog_below[yi, xi]) / 2.0

            # 3D Hessian values
            dxx = dog_curr[yi, xi + 1] + dog_curr[yi, xi - 1] - 2.0 * val
            dyy = dog_curr[yi + 1, xi] + dog_curr[yi - 1, xi] - 2.0 * val
            dss = dog_above[yi, xi] + dog_below[yi, xi] - 2.0 * val
            dxy = (
                dog_curr[yi + 1, xi + 1]
                - dog_curr[yi + 1, xi - 1]
                - dog_curr[yi - 1, xi + 1]
                + dog_curr[yi - 1, xi - 1]
            ) / 4.0
            dxs = (
                dog_above[yi, xi + 1]
                - dog_above[yi, xi - 1]
                - dog_below[yi, xi + 1]
                + dog_below[yi, xi - 1]
            ) / 4.0
            dys = (
                dog_above[yi + 1, xi]
                - dog_above[yi - 1, xi]
                - dog_below[yi + 1, xi]
                + dog_below[yi - 1, xi]
            ) / 4.0

            # Assemble the 3x3 Hessian and gradient for solving the offset (eq. 3 of SIFT paper)
            H = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
            g = np.array([dx, dy, ds])

            try:
                # x_hat = -H^{-1} * g (equation 3 from SIFT paper)
                offset = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                break

            # Check for convergence: offset < 0.5 in every dimension
            if abs(offset[0]) < 0.5 and abs(offset[1]) < 0.5 and abs(offset[2]) < 0.5:
                converged = True
                break

            # Move to the nearest integer sample point and retry
            xi += int(round(offset[0]))
            yi += int(round(offset[1]))
            s += int(round(offset[2]))

        if not converged:
            continue

        # Interpolated contrast: D(x_hat) = D + 0.5 * dD^T * x_hat  (from SIFT paper)
        contrast = dog_pyramid[oct][s][yi, xi] + 0.5 * np.dot(g, offset)

        refined_extrema.append((oct, s, xi + offset[0], yi + offset[1], contrast))

    return refined_extrema


def sift_remove_poor_extrema(
    dog_pyramid, dog_refined_extrema, contrast_threshold, edge_threshold, scales
):
    # Eliminate low-contrast keypoints using the interpolated contrast
    # from refinement (from OpenCV: |contr| * nOctaveLayers < contrastThreshold).
    final_keypoints = []
    for oct, scale, x, y, contrast in dog_refined_extrema:
        if abs(contrast) * scales < contrast_threshold:
            continue

        # Edge response rejection using 2x2 spatial Hessian (Lowe Section 4.1)
        ix, iy = int(round(x)), int(round(y))
        dog = dog_pyramid[oct][scale]

        # Boundary check for Hessian computation
        if (
            ix < SIFT_IMG_BORDER
            or iy < SIFT_IMG_BORDER
            or ix >= dog.shape[1] - SIFT_IMG_BORDER
            or iy >= dog.shape[0] - SIFT_IMG_BORDER
        ):
            continue

        dxx = dog[iy, ix + 1] + dog[iy, ix - 1] - 2.0 * dog[iy, ix]
        dyy = dog[iy + 1, ix] + dog[iy - 1, ix] - 2.0 * dog[iy, ix]
        dxy = (
            dog[iy + 1, ix + 1]
            - dog[iy + 1, ix - 1]
            - dog[iy - 1, ix + 1]
            + dog[iy - 1, ix - 1]
        ) / 4.0

        trace = dxx + dyy
        det = dxx * dyy - dxy * dxy

        if det <= 0 or (trace**2 * edge_threshold) >= ((edge_threshold + 1) ** 2 * det):
            continue

        final_keypoints.append((oct, scale, x, y))

    return final_keypoints


def apply_sift(
    img, sigma0=1.6, octaves=-1, scales=3, contrast_threshold=0.03, edge_threshold=10
):
    # Convert the image to grayscale
    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    img = img.astype(np.float32) / 255.0

    # Auto-compute octaves from image size if not specified.
    # After 2x upsampling, compute: round(log2(min(2*H, 2*W))) - 2
    # Originally from OpenCV implementation
    if octaves <= 0:
        min_dim = min(img.shape[0], img.shape[1]) * 2  # doubled image
        octaves = max(1, round(log2(min_dim)) - 2)

    # Build the DoG pyramid
    dog_pyramid = sift_build_dog_pyramid(img, sigma0, octaves, scales)
    print(f"Built DoG pyramid with {octaves} octaves and {scales} scales per octave")

    # Find the local extrema in the DoG pyramid
    dog_local_extrema = sift_extrema_detection(dog_pyramid)
    print(f"Detected {len(dog_local_extrema)} extrema before refinement")

    # Refine the extrema using 3D Taylor expansion to sub-pixel accuracy
    refined_extrema = sift_refine_extrema(dog_pyramid, dog_local_extrema)
    print(f"Refined to {len(refined_extrema)} extrema after refinement")

    # Eliminate low-contrast keypoints and edge responses
    keypoints = sift_remove_poor_extrema(
        dog_pyramid, refined_extrema, contrast_threshold, edge_threshold, scales
    )
    print(f"Final keypoints after filtering: {len(keypoints)}")

    # Scale keypoints back to original image coordinates.
    # Octave 0 uses a 2x upsampled image, so we divide by 2^(1-oct).
    return [(x / (2 ** (1 - oct)), y / (2 ** (1 - oct))) for oct, _, x, y in keypoints]


if __name__ == "__main__":
    img = cv.imread("lenna.png")
    kp = apply_sift(img)

    # Draw the keypoints on the image as blue pluses
    for point in kp:
        x, y = int(point[0]), int(point[1])
        size = 5

        # Draw plus sign
        cv.line(img, (x - size // 2, y), (x + size // 2, y), (255, 0, 0), 1)
        cv.line(img, (x, y - size // 2), (x, y + size // 2), (255, 0, 0), 1)

    # Add text to note this is a custom SIFT implementation
    cv.putText(
        img,
        "Custom SIFT",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
        cv.LINE_AA,
    )

    cv.imwrite("lenna_custom_sift.png", img)
