import atexit
import os
import time
from dataclasses import dataclass

import cv2 as cv
import mediapipe as mp
import numpy as np
import requests
from cv2.typing import MatLike
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.gesture_recognizer import (
    _RunningMode as VisionRunningMode,
    GestureRecognizer,
    GestureRecognizerOptions,
    GestureRecognizerResult,
)
from mediapipe.tasks.python.vision.image_segmenter import (
    ImageSegmenter,
    ImageSegmenterOptions,
)

UPDATE_RATE = 30.0  # in Hz
SCREEN_FLASH_PERIOD = 0.1  # s
GESTURE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
BASE_GEST_DICT = {
    "None": 0,
    "Closed_Fist": 0,
    "Open_Palm": 0,
    "Pointing_Up": 0,
    "Thumb_Down": 0,
    "Thumb_Up": 0,
    "Victory": 0,
    "ILoveYou": 0,
}
BACKGROUND_SEP_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"

# Confetti effect parameters
CONFETTI_ADD_RATE = 3  # Number of confetti pieces to add per frame
CONFETTI_RESET_TIME = 1.0  # Time before clearing the confetti array (in seconds)

# Cartoon effect parameters
CARTOON_BLUR_SIZE = 3  # Size of initial median blur kernel for cartoon effect
CARTOON_INTENSITY = 2  # Higher values create a more pronounced cartoon effect
CARTOON_EDGE_BLUR = 3  # Blur kernel size for cartoon edges (to reduce jaggedness)

# Fireworks effect parameters
FIREWORKS_ADD_CHANCE = 0.075  # Chance to add a new firework each frame (0 to 1)
FIREWORKS_RESET_TIME = 1.0  # Time before clearing the fireworks array (in seconds)
FIREWORK_GROWTH_LIMIT = 5  # Maximum growth factor (relative to initial size)
FIREWORK_GROWTH_MULTIPLIER = 2  # Multiplier for growth speed (higher is faster)


@dataclass
class ConfettiPiece:
    x: int
    y: int
    color: tuple
    size: int


@dataclass
class Firework:
    x: int
    y: int
    color: tuple
    init_size: int
    curr_size: int


def do_nothing(x):
    pass


class PhotoBooth:
    def __init__(self):
        # Internal state tracking
        self.flash_frames_remain = 0
        self.taking_video = False
        self.grayscale = False
        self.thresholding = False
        self.crazy_colors = False
        self.confetti = False
        self.confetti_pieces: list[ConfettiPiece] = []
        self.last_confetti_time = 0
        self.cartoon = False
        self.fireworks = False
        self.firework_list: list[Firework] = []
        self.last_firework_time = 0

        # Create an output directory if it doesn't exist
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = os.path.join(curr_dir, "output")
        os.makedirs(self.output_dir, exist_ok=True)

        # Find the existing images and videos to avoid overwriting
        self.existing_images = len(
            [
                f
                for f in os.listdir(self.output_dir)
                if f.startswith("img_") and f.endswith(".jpg")
            ]
        )
        self.existing_videos = len(
            [
                f
                for f in os.listdir(self.output_dir)
                if f.startswith("video_") and f.endswith(".avi")
            ]
        )

        self.generate_window(first_init=True)
        self.cap = cv.VideoCapture(0, cv.CAP_V4L2)
        if not self.cap.isOpened():
            print("Unable to open camera")
            exit()

        atexit.register(self.auto_cleanup)

        # Pull a frame
        ret, frame = self.cap.read()

        if not ret:
            print("Can't receive frame. Exiting ...")
            exit()

        # Calculate positional values
        self.font_scale = frame.shape[1] / 1280  # Scale based on frame width
        timestamp = time.strftime("%Y/%m/%d %H:%M")
        self.text_size = cv.getTextSize(
            timestamp, cv.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
        )[0]
        self.timestamp_x = frame.shape[1] - self.text_size[0] - 10
        self.timestamp_y = frame.shape[0] - 10

        # Download the models if they doesn't exist
        self.download_model(GESTURE_MODEL_URL, "gesture_recognizer.task")
        self.download_model(BACKGROUND_SEP_MODEL_URL, "background_separator.tflite")

        # Set up the gesture recognizer
        base_options = BaseOptions(model_asset_path="gesture_recognizer.task")
        options = GestureRecognizerOptions(
            base_options=base_options,
            num_hands=2,
            running_mode=VisionRunningMode.VIDEO,
        )
        self.gest_recog = GestureRecognizer.create_from_options(options)
        self.curr_gestures = BASE_GEST_DICT.copy()

        # Set up the background separator
        options = ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path="background_separator.tflite"),
            running_mode=VisionRunningMode.VIDEO,
            output_category_mask=True,
        )
        self.background_sep = ImageSegmenter.create_from_options(options)

    def download_model(self, url: str, filename: str):
        if not os.path.exists(filename):
            response = requests.get(url, stream=True)
            if response.status_code != 200:
                print(f"Failed to download {filename}")
                exit()

            print(f"Downloading {filename}...")
            with open(filename, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"{filename} downloaded successfully")

    def generate_window(self, first_init=False):
        if not first_init:
            # Save the current zoom value
            zoom = self.read_trackbar("Zoom")

            # Delete the old window
            cv.destroyWindow("PhotoBooth")

        # Create a new window and trackbar
        cv.namedWindow("PhotoBooth")
        cv.createTrackbar("Zoom", "PhotoBooth", 1, 100, do_nothing)
        cv.setTrackbarMin("Zoom", "PhotoBooth", 1)

        if not first_init:
            # Restore the zoom value
            cv.setTrackbarPos("Zoom", "PhotoBooth", zoom)

    def read_trackbar(self, name: str):
        try:
            return cv.getTrackbarPos(name, "PhotoBooth")
        except cv.error:
            print("Window was closed. Exiting...")
            self.manual_cleanup()
            exit(0)

    def apply_zoom(self, frame: MatLike):
        zoom_level = (self.read_trackbar("Zoom") + 9) / 10.0

        if zoom_level > 1:
            # Calculate cropping sizes
            center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
            new_width = int(frame.shape[1] / zoom_level)
            new_height = int(frame.shape[0] / zoom_level)
            old_size = (frame.shape[1], frame.shape[0])

            # Crop and resize the frame
            x1 = max(0, center_x - new_width // 2)
            y1 = max(0, center_y - new_height // 2)
            x2 = min(frame.shape[1], center_x + new_width // 2)
            y2 = min(frame.shape[0], center_y + new_height // 2)
            crop = frame[y1:y2, x1:x2]
            frame[:] = cv.resize(crop, old_size)

    def detect_gestures(self, frame: MatLike):
        # Construct a mediapipe image from the frame
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect the gestures in the image
        curr_time = int(time.time() * 1000)  # Current time in milliseconds
        recognition_result: GestureRecognizerResult = (
            self.gest_recog.recognize_for_video(image, curr_time)
        )

        # Create a copy of the base gesture dictionary to update with the current results
        self.curr_gestures = BASE_GEST_DICT.copy()

        if len(recognition_result.gestures) == 0:
            # No gestures detected, just exit the function
            return

        # Increment the gesture counts in the dictionary
        for gesture in recognition_result.gestures:
            self.curr_gestures[gesture[0].category_name] += 1

    def get_background_mask(self, frame: MatLike):
        # Construct a mediapipe image from the frame
        # Model expects a 256x256 RGB image
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Get the segmentation mask
        curr_time = int(time.time() * 1000)  # Current time in milliseconds
        seg_result = self.background_sep.segment_for_video(image, curr_time)

        # Convert the category mask to a binary mask (0 for foreground, 1 for background)
        category_mask = seg_result.category_mask
        condition = category_mask.numpy_view().squeeze(-1) > 0.1
        return np.where(condition[..., None], 0, 1).astype(np.uint8)

    def toggle_from_gestures(self):
        self.grayscale = self.curr_gestures["Thumb_Down"] == 1
        if self.grayscale:
            self.thresholding = False
            self.crazy_colors = False
            self.confetti = False
            self.cartoon = False
            self.fireworks = False
            return  # Only allow one effect at a time

        self.thresholding = self.curr_gestures["Thumb_Down"] == 2
        if self.thresholding:
            self.crazy_colors = False
            self.confetti = False
            self.cartoon = False
            self.fireworks = False
            return  # Only allow one effect at a time

        self.crazy_colors = self.curr_gestures["ILoveYou"] == 2
        if self.crazy_colors:
            self.confetti = False
            self.cartoon = False
            self.fireworks = False
            return  # Only allow one effect at a time

        self.confetti = self.curr_gestures["Victory"] == 2
        if self.confetti:
            self.cartoon = False
            self.fireworks = False
            return  # Only allow one effect at a time

        self.cartoon = self.curr_gestures["Thumb_Up"] == 1
        if self.cartoon:
            self.fireworks = False
            return  # Only allow one effect at a time

        self.fireworks = self.curr_gestures["Thumb_Up"] == 2

    def grayscale_image(self, frame: MatLike):
        if not self.grayscale:
            return

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        frame[:] = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)

    def threshold_image(self, frame: MatLike):
        if not self.thresholding:
            return

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray = cv.GaussianBlur(gray, (5, 5), 0)  # Reduce noise
        thresh = cv.adaptiveThreshold(
            gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2
        )
        frame[:] = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)

    def crazy_color_image(self, frame: MatLike):
        if not self.crazy_colors:
            return

        # Apply a color map to create a "crazy colors" effect
        frame[:] = cv.applyColorMap(frame, cv.COLORMAP_JET)

    def apply_confetti(self, frame: MatLike):
        if not self.confetti:
            return

        current_time = time.time()
        if current_time - self.last_confetti_time > CONFETTI_RESET_TIME:
            self.confetti_pieces.clear()  # Clear confetti after reset time

        # Move the existing confetti pieces downwards and remove those that go off-screen
        for piece in self.confetti_pieces:
            piece.y += piece.size  # Move down by the size of the piece
        self.confetti_pieces = [
            piece for piece in self.confetti_pieces if piece.y < frame.shape[0]
        ]

        # Add new confetti pieces
        for _ in range(CONFETTI_ADD_RATE):
            x = np.random.randint(0, frame.shape[1])
            y = 0  # Start at the top of the frame
            color = np.random.randint(0, 256, size=3).tolist()  # Random color
            size = np.random.randint(5, 15)  # Random size
            self.confetti_pieces.append(ConfettiPiece(x, y, color, size))

        # Find the background and save the original frame
        background_mask = self.get_background_mask(frame)
        orig_frame = frame.copy()

        # Draw confetti on the frame
        for piece in self.confetti_pieces:
            cv.circle(frame, (piece.x, piece.y), piece.size, piece.color, -1)

        # Draw the cutout on top of the fireworks to ensure the person is not obscured
        frame[:] = np.where(background_mask == 1, orig_frame, frame)

        # Update the last confetti time to prevent a reset
        self.last_confetti_time = current_time

    def apply_cartoon(self, frame: MatLike):
        if not self.cartoon:
            return

        # Apply a bilateral filter to reduce color palette
        color = cv.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)

        # Convert to grayscale and apply median blur
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray = cv.medianBlur(gray, CARTOON_BLUR_SIZE)

        # Detect edges using adaptive thresholding
        edges = cv.adaptiveThreshold(
            gray,
            255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY,
            9,
            CARTOON_INTENSITY,
        )

        # Reduce jagged/tiny edges
        edges = cv.medianBlur(edges, CARTOON_EDGE_BLUR)

        # Combine color image with edges
        cartoon = cv.bitwise_and(color, color, mask=edges)
        frame[:] = cartoon

    def apply_fireworks(self, frame: MatLike):
        if not self.fireworks:
            return

        current_time = time.time()
        if current_time - self.last_firework_time > FIREWORKS_RESET_TIME:
            self.firework_list.clear()  # Clear fireworks after reset time

        # Expand the existing fireworks (simulating explosion)
        for firework in self.firework_list:
            firework.curr_size += int(
                firework.init_size
                * FIREWORK_GROWTH_LIMIT
                / firework.curr_size
                * FIREWORK_GROWTH_MULTIPLIER
            )

        # Remove those that expand too much
        self.firework_list = [
            firework
            for firework in self.firework_list
            if firework.curr_size < firework.init_size * FIREWORK_GROWTH_LIMIT
        ]

        # Add a new firework if the random chance is met
        if np.random.rand() < FIREWORKS_ADD_CHANCE:
            x = np.random.randint(0, frame.shape[1])
            y = np.random.randint(0, frame.shape[0])
            color = np.random.randint(0, 256, size=3).tolist()  # Random color
            size = np.random.randint(10, 25)  # Random size
            self.firework_list.append(Firework(x, y, color, size, size))

        # Find the background and save the original frame
        background_mask = self.get_background_mask(frame)
        orig_frame = frame.copy()

        # Draw fireworks on the frame
        for firework in self.firework_list:
            cv.circle(
                frame,
                (firework.x, firework.y),
                firework.curr_size,
                firework.color,
                -1,
            )

        # Draw the cutout on top of the fireworks to ensure the person is not obscured
        frame[:] = np.where(background_mask == 1, orig_frame, frame)

        # Update the last fireworks time to prevent a reset
        self.last_firework_time = current_time

    def apply_timestamp(self, frame: MatLike):
        timestamp = time.strftime("%Y/%m/%d %H:%M")
        cv.putText(
            frame,
            timestamp,
            (self.timestamp_x, self.timestamp_y),
            cv.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )

    def save_image(self, frame):
        self.existing_images += 1
        cv.imwrite(
            os.path.join(self.output_dir, f"img_{self.existing_images}.jpg"), frame
        )
        print(f"Image captured and saved as 'img_{self.existing_images}.jpg'")

        # Trigger screen flash
        self.flash_frames_remain = int(SCREEN_FLASH_PERIOD * UPDATE_RATE)

    def start_taking_video(self, frame):
        # Create a VideoWriter object using the current frame size
        self.existing_videos += 1
        height, width = frame.shape[:2]
        fourcc = cv.VideoWriter_fourcc(*"MJPG")
        self.out = cv.VideoWriter(
            os.path.join(self.output_dir, f"video_{self.existing_videos}.avi"),
            fourcc,
            UPDATE_RATE,
            (width, height),
        )

        if not self.out.isOpened():
            print("Failed to open video writer")
            self.taking_video = False
            return

        print(f"Started recording video 'video_{self.existing_videos}.avi'")

    def add_frame_to_video(self, frame):
        self.out.write(frame)

    def stop_taking_video(self):
        self.out.release()
        print(f"Video saved as 'video_{self.existing_videos}.avi'")

    def update(self):
        start_time = time.time()
        ret, frame = self.cap.read()

        if not ret:
            print("Can't receive frame. Exiting ...")
            return False

        # Apply zoom based on trackbar position
        self.apply_zoom(frame)

        # Detect gestures and toggle their respective effects
        # Note that this is done before any visual changes to the frame
        self.detect_gestures(frame)
        self.toggle_from_gestures()

        # Apply visual effects based on gesture counts
        self.grayscale_image(frame)
        self.threshold_image(frame)
        self.crazy_color_image(frame)
        self.apply_confetti(frame)
        self.apply_cartoon(frame)
        self.apply_fireworks(frame)

        # Add a date and time stamp in the bottom right corner
        self.apply_timestamp(frame)

        # Process key inputs
        key = cv.waitKey(1)
        if key == ord("c"):
            self.save_image(frame)
        elif key == ord("v"):
            self.taking_video = not self.taking_video
            if self.taking_video:
                self.start_taking_video(frame)
            else:
                self.stop_taking_video()
        elif key == 27:  # ESC key
            # Exit the loop
            self.manual_cleanup()
            return False

        if self.taking_video:
            self.add_frame_to_video(frame)

        # Add the screen flash if there are frames
        if self.flash_frames_remain > 0:
            frame[:] = 255  # Set frame to white
            self.flash_frames_remain -= 1

        # Display the resulting frame
        cv.imshow("PhotoBooth", frame)

        # Throttle the loop
        elapsed_time = time.time() - start_time
        sleep_time = max(0, (1.0 / UPDATE_RATE) - elapsed_time)
        time.sleep(sleep_time)

        return True  # Continue running

    def manual_cleanup(self):
        atexit.unregister(self.auto_cleanup)
        self.auto_cleanup()

    def auto_cleanup(self):
        if self.taking_video:
            self.stop_taking_video()
        self.cap.release()
        self.gest_recog.close()
        self.background_sep.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    photo_booth = PhotoBooth()
    while photo_booth.update():
        pass
