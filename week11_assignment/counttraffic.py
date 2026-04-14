import os
import sys
from dataclasses import dataclass
from time import time

import cv2 as cv
import numpy as np
import requests
from ultralytics import YOLO
from ultralytics.engine.results import Boxes, Results

# Settings
VIDEO_NAME = "TrafficVideo.mp4"
VIDEO_URL = "https://drive.usercontent.google.com/download?id=1O15jClYf2IP3tWXGKX0hARMP5ktqHw43&export=download&authuser=0&confirm=t&uuid=dae56899-5267-4480-895b-08e017ab9bd3&at=ALBwUglAHVVEz1v4890IrG_DS5Ti%3A1775687716831"
CROSSWALK_HSV_LOWER = (48, 0, 206)
CROSSWALK_HSV_UPPER = (114, 16, 255)
DISPLAY_TEXT_TOP = 40
DISPLAY_TEXT_SPACING = 30
MIN_DETECTION_AREA = 10000
FRAMES_TILL_REMOVAL = 100
MAX_AREA_DIFF_BIAS = 0.75  # Formula: max_area_diff = missed frames * scale + bias
MAX_AREA_DIFF_SCALE = 0.0 / FRAMES_TILL_REMOVAL
MAX_CENTER_DIST_BIAS = 0.1  # Formula: max_center_dist = sqrt(largest_width) * (missed frames * scale + bias)
MAX_CENTER_DIST_SCALE = 0.35 / FRAMES_TILL_REMOVAL
CEN_DIST_WEIGHT = (
    3  # Weight for center distance in the matching score compared to area difference
)
OVERLAP_IOU_THRESHOLD = (
    0.01  # IOU for to boxes to be considered overlapping during filtering
)
NMS_IOU_THRESHOLD = (
    0.1  # Non-maximum suppression threshold for filtering overlapping detections
)
CROSS_IOU_THRESHOLD = (
    0.01  # IOU threshold for counting a cross with the crosswalk polygon
)
CROSS_FRAME_DELAY = 100  # Minimum number of frames after crossing before the same detection can cross again
COLOR_LIST = [
    (255, 0, 0),  # Blue
    (0, 255, 0),  # Green
    (0, 0, 255),  # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
]


# Constants
YOLO_CLASSES = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
}

# Variables
crosses = [0, 0, 0]  # [people, bicycles, cars]
counts = [0, 0, 0]  # [people, bicycles, cars]
detections = []  # List of Detection instances


# Detection dataclass
@dataclass
class Detection:
    cls: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    id: int = -1  # Unique ID for tracking
    last_frame: int = -1
    was_crossing: bool = False
    last_crossing_frame: int = -1

    def bb_pts(self):
        x1, y1, x2, y2 = self.bbox
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])

    def bb_area(self):
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    def bb_center(self):
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    def bb_width(self):
        x1, _, x2, _ = self.bbox
        return x2 - x1


def find_pedestrian_crosswalk(frame):
    # Save the original frame for debugging
    cv.imwrite("crosswalk_original.jpg", frame)

    # Convert the frame to HSV color space
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # Threshold the image to get a binary image
    binary = cv.inRange(hsv, CROSSWALK_HSV_LOWER, CROSSWALK_HSV_UPPER)

    # Clean up the binary image using morphological operations
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5))
    binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
    cv.imwrite("crosswalk_binary.jpg", binary)

    # Select the two largest contours, which should correspond to the pedestrian lines
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv.contourArea, reverse=True)[:2]

    # Save the contours on the original frame for debugging
    debug_frame = frame.copy()
    cv.drawContours(debug_frame, contours, -1, (0, 255, 0), 2)
    cv.imwrite("crosswalk_contours.jpg", debug_frame)

    # Put bounding boxes around the contours
    lines = []
    for contour in contours:
        # Loop over epsilon values till only 4 points remain
        ep = 0.01 * cv.arcLength(contour, True)
        while True:
            approx = cv.approxPolyDP(contour, ep, True)
            if len(approx) == 4:
                # Sort the points in the contour in clockwise order
                approx = approx.reshape((4, 2))
                center = np.mean(approx, axis=0)
                angles = np.arctan2(approx[:, 1] - center[1], approx[:, 0] - center[0])
                sorted_indices = np.argsort(angles)
                approx = approx[sorted_indices]
                lines.append(approx)
                break
            ep += 0.01 * cv.arcLength(contour, True)

    # Save the lines on the original frame for debugging
    debug_frame = frame.copy()
    for line in lines:
        cv.polylines(debug_frame, [line], isClosed=True, color=(255, 0, 0), thickness=2)
    cv.imwrite("crosswalk_lines.jpg", debug_frame)

    # Determine which line is the left and which is the right by comparing their x-coordinates
    lines = sorted(lines, key=lambda line: np.mean(line[:, 0]))
    left_line, right_line = lines[0], lines[1]

    # Get the outer coordinates of a polygon that covers the crosswalk
    crosswalk = np.array(
        [left_line[2], left_line[1], right_line[0], right_line[3]],
        dtype=np.int32,
    ).reshape((-1, 1, 2))

    # Save the crosswalk polygon on the original frame for debugging
    debug_frame = frame.copy()
    cv.polylines(
        debug_frame, [crosswalk], isClosed=True, color=(255, 0, 0), thickness=2
    )
    cv.imwrite("crosswalk_polygon.jpg", debug_frame)

    return crosswalk


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # There is no overlap
    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0

    return inter / union


def overlaps_with(name: str, curr_box, boxes: Boxes, prev_detections: list[Detection]):
    # Check the other detections in the frame
    for j in range(len(boxes.cls)):
        if boxes.cls[j].item() == YOLO_CLASSES[name]:
            # Check if the boxes overlap
            test_box = boxes.xyxy[j].cpu().numpy()
            if iou(curr_box, test_box) > OVERLAP_IOU_THRESHOLD:
                return True

    # Check the previous detections in the frame
    for detection in prev_detections:
        if detection.cls == YOLO_CLASSES[name]:
            test_box = detection.bbox
            if iou(curr_box, test_box) > OVERLAP_IOU_THRESHOLD:
                return True

    return False


def filter_detections(model_results: Results, prev_detections: list[Detection]):
    detections = []
    boxes = model_results.boxes
    for i in range(len(boxes.cls)):

        # Filter check the area of the box
        area = boxes.xywh[i, 2].item() * boxes.xywh[i, 3].item()
        if area <= MIN_DETECTION_AREA:
            continue

        # Ignore if person is touching a bicycle or car
        # They are likely riding it/riding in it and not crossing as a pedestrian
        if boxes.cls[i].item() == YOLO_CLASSES["person"]:
            curr_box = boxes.xyxy[i].cpu().numpy()
            if overlaps_with("bicycle", curr_box, boxes, prev_detections):
                continue
            if overlaps_with("car", curr_box, boxes, prev_detections):
                continue

        # Ignore if bicycle is touching a car
        # The bike is likely on the back of the car and not crossing as a bicycle
        if boxes.cls[i].item() == YOLO_CLASSES["bicycle"]:
            curr_box = boxes.xyxy[i].cpu().numpy()
            if overlaps_with("car", curr_box, boxes, prev_detections):
                continue

        # Compare this detection's IOU to the other detections
        # Only keep the higher confidence detection if they overlap too much
        keep = True
        for j in range(len(boxes.cls)):
            if i == j:
                continue
            curr_box = boxes.xyxy[i].cpu().numpy()
            test_box = boxes.xyxy[j].cpu().numpy()
            if (
                iou(curr_box, test_box) > NMS_IOU_THRESHOLD
                and boxes.cls[i].item() == boxes.cls[j].item()
                and boxes.conf[i] < boxes.conf[j]
            ):
                keep = False
                break
        if not keep:
            continue

        # If we made it here, this must be the best valid detection
        detections.append(
            Detection(
                cls=int(boxes.cls[i].item()),
                bbox=boxes.xyxy[i].cpu().numpy(),
            )
        )

    return detections


def match_score(detect: Detection, other: Detection):
    # Check that the classes match
    if detect.cls != other.cls:
        return None

    # Compare the area of the bounding boxes and check if they are close enough
    area_diff = abs(detect.bb_area() - other.bb_area()) / max(
        detect.bb_area(), other.bb_area()
    )
    max_area_diff = (
        abs(detect.last_frame - other.last_frame) * MAX_AREA_DIFF_SCALE
        + MAX_AREA_DIFF_BIAS
    )
    if area_diff > max_area_diff:
        return None

    # Check that the centers of the bounding boxes are close enough
    center_dist = np.linalg.norm(detect.bb_center() - other.bb_center())
    largest_width = max(detect.bb_width(), other.bb_width())
    max_center_dist_factor = (
        abs(detect.last_frame - other.last_frame) * MAX_CENTER_DIST_SCALE
        + MAX_CENTER_DIST_BIAS
    )
    if (
        center_dist / largest_width > max_center_dist_factor
    ):  # Threshold based on the size of the detection
        return None

    # Return a score based on the area difference and center distance (lower is better)
    return np.sqrt(area_diff) + center_dist / largest_width * CEN_DIST_WEIGHT


def process_detections(
    prev_detections: list[Detection],
    new_detections: list[Detection],
    frame_num: int,
    counts: list[int],
):
    output = []

    # Check if each detection matches any previous one
    for new_detect in new_detections:
        best_match_index = None
        best_match_score = float("inf")
        for prev_idx, prev_detect in enumerate(prev_detections):
            score = match_score(new_detect, prev_detect)
            if score is not None and score < best_match_score:
                best_match_score = score
                best_match_index = prev_idx

        # If a match is found, update the existing detection with the new and keep the same ID
        if best_match_index is not None:
            matched_detect = prev_detections.pop(best_match_index)
            matched_detect.last_frame = frame_num
            matched_detect.bbox = new_detect.bbox  # Update bbox to the latest detection
            output.append(matched_detect)
            continue

        # If no match was found, set the ID of the new detection and add it to the output list
        new_detect.id = counts[new_detect.cls]
        counts[new_detect.cls] += 1
        new_detect.last_frame = frame_num
        output.append(new_detect)

    # Copy over the detections from previous frames not detected in the current frame
    # Preserves occluded detections for a few frames until they are removed
    for prev_detect in prev_detections:
        if frame_num - prev_detect.last_frame < FRAMES_TILL_REMOVAL:
            output.append(prev_detect)

    # Overwrite the previous detections list with the new one for the next frame
    prev_detections.clear()
    prev_detections.extend(output)


def is_crossing(detect: Detection, frame_shape, test_frame):
    # Create a mask for the detection's bounding box
    detect_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = map(int, detect.bbox)
    cv.rectangle(detect_mask, (x1, y1), (x2, y2), 255, -1)

    # Compute the IOU of the detection's mask and the crosswalk mask
    intersection = cv.bitwise_and(test_frame, detect_mask)
    union = cv.bitwise_or(test_frame, detect_mask)
    iou_score = np.sum(intersection) / np.sum(union)

    # If the IOU is above a threshold, count it as a cross
    return iou_score > CROSS_IOU_THRESHOLD


def check_crosses(
    frame_shape, frame_num, detections: list[Detection], crosswalk, crosses
):
    # Create a blank binary image to test overlap with the crosswalk
    test_frame = np.zeros(frame_shape[:2], dtype=np.uint8)

    # Draw the crosswalk polygon on the test image
    cv.fillPoly(test_frame, [crosswalk], 255)

    for detect in detections:
        current_crossing = is_crossing(detect, frame_shape, test_frame)

        # Only make changes when the state changes to avoid double counting
        if current_crossing and not detect.was_crossing:
            frame_delay_passed = (
                detect.last_crossing_frame == -1
                or detect.last_crossing_frame + CROSS_FRAME_DELAY < frame_num
            )
            if frame_delay_passed:
                crosses[detect.cls] += 1
            detect.was_crossing = True
            detect.last_crossing_frame = frame_num
        elif not current_crossing and detect.was_crossing:
            detect.was_crossing = False


def label_frame(frame, crosswalk, detections: list[Detection]):
    # Plot the segmented crosswalk polygon
    if crosswalk is not None:
        cv.polylines(frame, [crosswalk], isClosed=True, color=(255, 0, 0), thickness=2)

    # Plot the model results
    for detect in detections:
        x1, y1, x2, y2 = map(int, detect.bbox)
        label = f"{model.names[detect.cls]} - ID {detect.id}"
        color = COLOR_LIST[(detect.cls * 2 + detect.id) % len(COLOR_LIST)]
        cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )


def display_crosses(frame):
    # Blue rectangle background
    cv.rectangle(frame, (10, 10), (260, 115), (255, 0, 0), -1)

    # Cross counts
    cv.putText(
        frame,
        f"People crossed: {crosses[0]}",
        (20, DISPLAY_TEXT_TOP),
        cv.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    cv.putText(
        frame,
        f"Bicycles crossed: {crosses[1]}",
        (20, DISPLAY_TEXT_TOP + DISPLAY_TEXT_SPACING),
        cv.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    cv.putText(
        frame,
        f"Cars crossed: {crosses[2]}",
        (20, DISPLAY_TEXT_TOP + 2 * DISPLAY_TEXT_SPACING),
        cv.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )


# Download the video if it doesn't exist
if not os.path.exists(VIDEO_NAME):
    # From: https://stackoverflow.com/a/15645088
    with open(VIDEO_NAME, "wb") as f:
        print("Downloading %s" % VIDEO_NAME)
        response = requests.get(VIDEO_URL, stream=True)
        total_length = response.headers.get("content-length")

        if total_length is None:  # no content length header
            f.write(response.content)
        else:
            dl = 0
            total_length = int(total_length)
            for data in response.iter_content(chunk_size=4096):
                dl += len(data)
                f.write(data)
                done = int(50 * dl / total_length)
                sys.stdout.write(
                    f"\r[{'=' * done}{' ' * (50-done)}] {dl/total_length:.2%}"
                )
                sys.stdout.flush()
    print("\nDownload complete.")
else:
    print(f"{VIDEO_NAME} already exists, skipping download.")


# Load the video using OpenCV
video = cv.VideoCapture(VIDEO_NAME)

# Create an output video writer
fourcc = cv.VideoWriter_fourcc(*"mp4v")
output_video = cv.VideoWriter(
    "output.mp4",
    fourcc,
    video.get(cv.CAP_PROP_FPS),
    (int(video.get(cv.CAP_PROP_FRAME_WIDTH)), int(video.get(cv.CAP_PROP_FRAME_HEIGHT))),
)

# Initialize the model
model = YOLO("yolo26m.pt")

# Loop through the frames of the video
start_time = time()
frame_num = 0
crosswalk = None
while True:
    ret, frame = video.read()
    if not ret:
        break

    if crosswalk is None:
        # Segment the pedestrian lines
        # This only has to be done once since camera is stationary
        crosswalk = find_pedestrian_crosswalk(frame)

    # Run detection on the frame
    results = model.predict(
        frame,
        conf=0.60,
        verbose=False,
        classes=list(YOLO_CLASSES.values()),
    )[0]

    # Filter and process the detections
    new_detections = filter_detections(results, detections)
    process_detections(detections, new_detections, frame_num, counts)
    check_crosses(frame.shape, frame_num, detections, crosswalk, crosses)

    # Annotate the frame
    label_frame(frame, crosswalk, detections)
    display_crosses(frame)

    # Save the frame to the output video
    output_video.write(frame)
    frame_num += 1

    print(
        f"Processing frame {frame_num} of {video.get(cv.CAP_PROP_FRAME_COUNT):.0f}",
        end="\r",
    )

# Print the final time
print(f"\nFinished processing all frames in {time() - start_time:.2f} seconds.")

# Release the video objects
video.release()
output_video.release()
