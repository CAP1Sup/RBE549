import cv2 as cv
import numpy as np
import open3d as o3d

# Settings
DRAW_EPILINES = True
BAD_MATCH_THRESHOLD = 0.02  # Threshold for considering a match as bad based on the epipolar constraint value
NEIGHBORHOOD_SIZE = (
    3  # Size of the neighborhood for computing dominant color (in pixels, must be odd)
)


# Load the images
left_img = cv.imread("left.jpg")
right_img = cv.imread("right.jpg")

# Load the camera calibration
calib = np.load("part0/initial_calib.npy", allow_pickle=True).item()
K = calib["camera_matrix"]
dist_mat = calib["distortion_coefficients"]

# Undistort the images using the calibration parameters
left_img = cv.undistort(left_img, K, dist_mat)
right_img = cv.undistort(right_img, K, dist_mat)

# Apply SIFT feature detection
sift = cv.SIFT_create()
kps_left, descriptors_left = sift.detectAndCompute(left_img, None)
kps_right, descriptors_right = sift.detectAndCompute(right_img, None)

# Visualize the SIFT keypoints
left_img_with_kps = left_img.copy()
right_img_with_kps = right_img.copy()
for kp in kps_left:
    cv.circle(
        left_img_with_kps,
        (int(kp.pt[0]), int(kp.pt[1])),
        int(kp.size / 2),  # Radius, not diameter
        (0, 0, 255),
        1,
    )
for kp in kps_right:
    cv.circle(
        right_img_with_kps,
        (int(kp.pt[0]), int(kp.pt[1])),
        int(kp.size / 2),  # Radius, not diameter
        (0, 255, 255),
        1,
    )

# Display the images with keypoints
cv.imshow("Left Image with SIFT Keypoints", left_img_with_kps)
cv.imshow("Right Image with SIFT Keypoints", right_img_with_kps)

# Calculate the correspondences using FLANN-based matcher
FLANN_INDEX_KDTREE = 0
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv.FlannBasedMatcher(index_params, search_params)
matches = flann.knnMatch(descriptors_left, descriptors_right, k=2)

# Filter the matches
good_matches = []
l_pts = []
r_pts = []
for m, n in matches:
    if m.distance < 0.8 * n.distance:
        good_matches.append(m)
        l_pts.append(kps_left[m.queryIdx].pt)
        r_pts.append(kps_right[m.trainIdx].pt)

# Draw the matches
matched_img = cv.drawMatches(
    left_img,
    kps_left,
    right_img,
    kps_right,
    good_matches,
    None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
)

# Display the matched image
cv.imshow("SIFT Matches", matched_img)

# Convert points to numpy arrays
l_pts = np.float32(l_pts)
r_pts = np.float32(r_pts)

# Calculate the fundamental matrix using RANSAC
F, mask = cv.findFundamentalMat(
    l_pts, r_pts, cv.FM_RANSAC, ransacReprojThreshold=2, confidence=0.99
)

# Keep only RANSAC inliers
inlier_mask = mask.ravel().astype(bool)
l_pts = l_pts[inlier_mask]
r_pts = r_pts[inlier_mask]

if DRAW_EPILINES:

    def draw_epilines(img1, img2, lines, pts1, pts2):
        r, c = img1.shape[0:2]
        for r, pt1, pt2 in zip(lines, pts1, pts2):
            color = tuple(np.random.randint(0, 255, 3).tolist())
            x0, y0 = map(int, [0, -r[2] / r[1]])
            x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
            img1 = cv.line(img1, (x0, y0), (x1, y1), color, 1)
            img1 = cv.circle(img1, tuple(np.int32(pt1)), 5, color, -1)
            img2 = cv.circle(img2, tuple(np.int32(pt2)), 5, color, -1)
        return img1, img2

    # Find epilines corresponding to points in right image and
    # draw its lines on left image
    lines1 = cv.computeCorrespondEpilines(r_pts.reshape(-1, 1, 2), 2, F)
    lines1 = lines1.reshape(-1, 3)
    left_with_epilines, img6 = draw_epilines(
        left_img.copy(), right_img.copy(), lines1, l_pts, r_pts
    )
    cv.imshow("Epilines in Left Image", left_with_epilines)

    # Find epilines corresponding to points in left image and
    # draw its lines on right image
    lines2 = cv.computeCorrespondEpilines(l_pts.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)
    right_with_epilines, img4 = draw_epilines(
        right_img.copy(), left_img.copy(), lines2, r_pts, l_pts
    )
    cv.imshow("Epilines in Right Image", right_with_epilines)

# Verify the constraint (qr^T * F * ql = 0) for all the selected correspondences
bad_matches = 0
for i in range(len(l_pts)):
    ql = [l_pts[i][0], l_pts[i][1], 1]
    qr = np.array([r_pts[i][0], r_pts[i][1], 1])
    qr_t = qr.reshape(1, 3)
    constraint_value = abs(qr_t @ F @ ql)
    if abs(constraint_value) > BAD_MATCH_THRESHOLD:
        print(f"Correspondence {i} is a bad match (value: {constraint_value})")
        bad_matches += 1
print(
    f"Total bad matches based on epipolar constraint ((qr^T * F * ql) > {BAD_MATCH_THRESHOLD}): {bad_matches} out of {len(l_pts)}"
)

# Calculate the essential matrix and its determinant
E = K.T @ F @ K
print(f"Determinant of Essential Matrix: {np.linalg.det(E):.7f}")

# Decompose the essential matrix to get the relative pose (R, t)
_, R, t, _ = cv.recoverPose(E, l_pts, r_pts, K)
print(f"Relative Rotation:\n{R}")
print(f"Relative Translation:\n{t}")

# Create the projection matrices for the first (origin) camera
P0 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))

# Generate the four valid [R|t] candidates from E decomposition.
R1, R2, t_dec = cv.decomposeEssentialMat(E)
possible_extrinsics = [
    (R1, t_dec),
    (R1, -t_dec),
    (R2, t_dec),
    (R2, -t_dec),
]


# Triangulation function from Hartley and Strum, Section 5.1 (1999)
def LinearLSTriangulation(u0, P0, u1, P1):
    # Build the matrix A for homogeneous equation system Ax = 0
    A = np.zeros((4, 4))
    A[0] = u0[0] * P0[2] - P0[0]
    A[1] = u0[1] * P0[2] - P0[1]
    A[2] = u1[0] * P1[2] - P1[0]
    A[3] = u1[1] * P1[2] - P1[1]

    # Decompose A using SVD and take the last column of V (or last row of Vt) as the solution
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]

    # Enforce the constraint: x = [x, y, z, 1]
    return X / X[3]


def dominant_color(img, pt):
    # Take the neighborhood around the point and compute the average BGR color
    x, y = int(round(pt[0])), int(round(pt[1]))
    y0 = max(0, y - NEIGHBORHOOD_SIZE)
    y1 = min(img.shape[0], y + NEIGHBORHOOD_SIZE + 1)
    x0 = max(0, x - NEIGHBORHOOD_SIZE)
    x1 = min(img.shape[1], x + NEIGHBORHOOD_SIZE + 1)
    neighborhood = img[y0:y1, x0:x1]

    avg = np.mean(neighborhood.reshape(-1, 3), axis=0)
    return tuple(avg.astype(np.uint8).tolist())


# Computes the average color of two color tuples
def avg_color(color1, color2):
    avg = []
    for i in range(len(color1)):
        avg.append((color1[i] + color2[i]) // 2)
    return tuple(avg)


# Computes the 3D points from the matched 2D points and the projection matrices
# Also computes their dominant colors if requested
def compute_3d_points(P0, P1, pts1, pts2, colors=True):
    points_3d = []
    point_colors = []
    for i in range(len(pts1)):
        pt = LinearLSTriangulation(pts1[i], P0, pts2[i], P1)
        points_3d.append(pt)

        if colors:
            point_colors.append(
                avg_color(
                    dominant_color(left_img, pts1[i]),
                    dominant_color(right_img, pts2[i]),
                )
            )
    points_3d = np.array(points_3d)
    point_colors = np.array(point_colors) if colors else None
    return points_3d, point_colors


# Triangulate points for each possible P1 and check the number of points in front of both cameras
pts_in_front_counts = []
for i, (R_cand, t_cand) in enumerate(possible_extrinsics):
    P1 = K @ np.hstack((R_cand, t_cand))
    points_3d, _ = compute_3d_points(P0, P1, l_pts, r_pts, colors=False)

    # Check the number of points that are in front of the first camera
    # Check the point coordinates in the second camera's frame to see if they are in front of the second camera
    points_3d_in_cam2 = (R_cand @ points_3d[:, :3].T + t_cand).T
    num_in_front = np.sum((points_3d[:, 2] > 0) & (points_3d_in_cam2[:, 2] > 0))
    pts_in_front_counts.append(num_in_front)
    print(
        f"Configuration {i+1}: Number of points in front of both cameras: {num_in_front}"
    )

# Select the configuration with the most points in front of both cameras
best_config = np.argmax(pts_in_front_counts)
print(f"Selecting configuration {best_config + 1} as best")
R_best, t_best = possible_extrinsics[best_config]
P1 = K @ np.hstack((R_best, t_best))

# Compute the 3D points and their colors using the best configuration
points_3d, point_colors = compute_3d_points(P0, P1, l_pts, r_pts)


# Estimate the reprojection error for each camera
def reprojection_error(points_3d, P, pts_2d):
    projected_pts = (P @ points_3d.T).T
    projected_pts /= projected_pts[:, 2][:, np.newaxis]
    error = np.linalg.norm(projected_pts[:, :2] - pts_2d, axis=1)
    return error


error_left = reprojection_error(points_3d, P0, l_pts)
error_right = reprojection_error(points_3d, P1, r_pts)
print(f"Average reprojection error for left camera: {np.mean(error_left)}")
print(f"Average reprojection error for right camera: {np.mean(error_right)}")


# Encodes a BGR color tuple into a single integer for PCD format
def bgr_to_pcd_color(bgr):
    b, g, r = bgr
    return (r << 16) | (g << 8) | b


def SavePCDToFile(points_3d, point_colors, filename):
    with open(filename, "w") as f:
        # Add the header for PCD format
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z rgb\n")
        f.write("SIZE 4 4 4 4\n")
        f.write("TYPE F F F U\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {len(points_3d)}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {len(points_3d)}\n")
        f.write("DATA ascii\n")

        # Write the 3D points and their colors to the file
        for point, color in zip(points_3d, point_colors):
            pcd_color = bgr_to_pcd_color(color)
            f.write(f"{point[0]} {point[1]} {point[2]} {pcd_color}\n")


# Save the 3D points to a file
SavePCDToFile(points_3d, point_colors, "reconstructed_points.pcd")

# Use Open3D to load and display the point cloud
pcd = o3d.io.read_point_cloud("reconstructed_points.pcd")
vis = o3d.visualization.Visualizer()
vis.create_window("Reconstructed Point Cloud")
vis.add_geometry(pcd)

# Save top and front views of the point cloud
ctr = vis.get_view_control()
ctr.set_front([0, 0, -1])  # Front view
ctr.set_up([0, -1, 0])
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("front_view.png")
ctr.set_front([0, -1, 0])  # Top view
ctr.set_up([0, 0, 1])
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("top_view.png")

# Add labels to the saved images
front_view = cv.imread("front_view.png")
top_view = cv.imread("top_view.png")
cv.putText(
    front_view,
    "Front View",
    (10, 60),
    cv.FONT_HERSHEY_SIMPLEX,
    2,
    (0, 0, 0),
    3,
)
cv.putText(
    top_view,
    "Top View",
    (10, 60),
    cv.FONT_HERSHEY_SIMPLEX,
    2,
    (0, 0, 0),
    3,
)
cv.imwrite("front_view.png", front_view)
cv.imwrite("top_view.png", top_view)

# Keep the windows open and responsive until the user closes one
displaying = True
while displaying:
    if cv.waitKey(1) != -1:
        displaying = False
    elif not vis.poll_events():
        displaying = False


vis.destroy_window()
cv.destroyAllWindows()
