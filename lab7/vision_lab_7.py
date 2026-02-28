import atexit
import os
import time
from threading import Event, Lock, Thread

import cv2 as cv
import numpy as np
from cv2.typing import MatLike
from pynput import keyboard

UPDATE_RATE = 30.0  # in Hz
SCREEN_FLASH_PERIOD = 0.1  # s
BORDER_THICKNESS = 0.01  # proportional to frame size
LOGO_SIZE_RATIO = 0.2  # logo height as a proportion of frame height
LOGO_BLEND_ALPHA = 0.3  # blending factor for logo overlay
TILING_BORDER_SIZE = 5  # pixels
SURF_THRESHOLD = 400  # Threshold for SURF keypoint detection

# HDR video settings
HDR_GAIN = 5
# Put medium last so the preview looks decent
EXPOSURE_VALUES = {"low": 100, "high": 625, "medium": 300}
SETTLE_FRAMES = (
    4  # Frames to discard after changing exposure (must exceed V4L2 buffer depth)
)
HDR_FRAME_DIV = len(EXPOSURE_VALUES) * (SETTLE_FRAMES + 1)


def do_nothing(x):
    pass


class PhotoBooth:
    def __init__(self):
        # Internal state tracking
        self.flash_frames_remain = 0
        self.taking_video = False
        self.extracting_pink = False
        self.rotating_image = False
        self.thresholding_image = False
        self.blurring_image = False
        self.sharpening_image = False
        self.sobel_x = False
        self.sobel_y = False
        self.canny = False
        self.displaying_4_edges = False
        self.detecting_harris = False
        self.detecting_sift = False
        self.detecting_book = False
        self.recording_hdr_video = Event()

        self.hdr_video_threads: list[Thread] = (
            []
        )  # List to keep track of HDR video threads

        self.pano_imgs = []  # List to store images for panorama stitching

        # Key press tracking for debouncing
        self.keys_pressed = set()
        self.keys_currently_down = set()

        # Set up keyboard listener
        self.keyboard_listener = keyboard.Listener(
            on_press=self._on_key_press, on_release=self._on_key_release
        )
        self.keyboard_listener.start()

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
                if (f.startswith("video_") and f.endswith(".avi"))
                or (f.startswith("hdr_final_") and f.endswith(".avi"))
            ]
        )

        self.generate_window(first_init=True)
        self.cap = cv.VideoCapture(0, cv.CAP_V4L2)
        self.cap_lock = Lock()
        if not self.cap.isOpened():
            print("Unable to open camera")
            exit()
        self.reset_cam_to_defaults()

        atexit.register(self.auto_cleanup)

        # Pull a frame
        with self.cap_lock:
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
        self.text_x = frame.shape[1] - self.text_size[0] - 10
        self.text_y = frame.shape[0] - 10
        self.border_thickness = int(
            BORDER_THICKNESS * min(frame.shape[0], frame.shape[1])
        )

        # Load the OpenCV logo
        self.logo = None
        logo_path = os.path.join(curr_dir, "opencv_logo.png")
        logo = cv.imread(logo_path)
        if logo is None:
            print("OpenCV logo not found. Skipping logo overlay.")
            return
        self.logo = logo

        # Resize logo based on frame size
        self.logo_height = int(LOGO_SIZE_RATIO * frame.shape[0])
        logo_aspect_ratio = self.logo.shape[1] / self.logo.shape[0]
        self.logo_width = int(self.logo_height * logo_aspect_ratio)
        self.logo_overlay = cv.resize(self.logo, (self.logo_width, self.logo_height))

        # Initialize SURF detector and FLANN matcher for book detection
        self.kp_detector = cv.xfeatures2d.SURF_create(SURF_THRESHOLD)
        FLANN_INDEX_KDTREE = 1
        self.kp_matcher = cv.FlannBasedMatcher(
            dict(algorithm=FLANN_INDEX_KDTREE, trees=5), dict(checks=50)
        )

        # Load the book cover image and compute its keypoints and descriptors
        book_img_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "my_book.jpg"
        )
        self.book_img = cv.imread(book_img_path, cv.IMREAD_GRAYSCALE)
        if self.book_img is None:
            print("Book cover image not found. Skipping book detection.")
            return

        self.book_kps, self.book_des = self.kp_detector.detectAndCompute(
            self.book_img, None
        )

        # Create pano stitcher
        self.pano_stitcher = cv.Stitcher_create()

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

        if self.blurring_image:
            cv.createTrackbar("Blur", "PhotoBooth", 5, 30, do_nothing)
            cv.setTrackbarMin("Blur", "PhotoBooth", 5)

        if self.sobel_x:
            cv.createTrackbar("Sobel X kernel size", "PhotoBooth", 1, 5, do_nothing)
            cv.setTrackbarMin("Sobel X kernel size", "PhotoBooth", 1)

        if self.sobel_y:
            cv.createTrackbar("Sobel Y kernel size", "PhotoBooth", 1, 5, do_nothing)
            cv.setTrackbarMin("Sobel Y kernel size", "PhotoBooth", 1)

        if self.canny:
            cv.createTrackbar("Canny Threshold 1", "PhotoBooth", 1, 5000, do_nothing)
            cv.setTrackbarMin("Canny Threshold 1", "PhotoBooth", 1)
            cv.createTrackbar("Canny Threshold 2", "PhotoBooth", 1, 5000, do_nothing)
            cv.setTrackbarMin("Canny Threshold 2", "PhotoBooth", 1)

    def read_trackbar(self, name: str):
        try:
            return cv.getTrackbarPos(name, "PhotoBooth")
        except cv.error:
            print("Window was closed. Exiting...")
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

    def apply_timestamp(self, frame: MatLike):
        timestamp = time.strftime("%Y/%m/%d %H:%M")
        cv.putText(
            frame,
            timestamp,
            (self.text_x, self.text_y),
            cv.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )

    def copy_corner(self, frame: MatLike):
        # Add padding to ensure that the full text is captured
        text_padding = 10
        frame[
            0 : self.text_size[1] + 2 * text_padding,
            -self.text_size[0] - 10 - 2 * text_padding : -10,
        ] = frame[
            self.text_y - self.text_size[1] - text_padding : self.text_y + text_padding,
            self.text_x - text_padding : self.text_x + self.text_size[0] + text_padding,
        ]

    def apply_logo(self, frame: MatLike):
        if self.logo is None:
            print("Logo not loaded. Skipping logo overlay.")
            return

        # Define the region of interest (ROI) in the frame
        roi = frame[10 : 10 + self.logo_height, 10 : 10 + self.logo_width]

        # Blend the logo with the ROI
        blended = cv.addWeighted(
            roi,
            1 - LOGO_BLEND_ALPHA,
            self.logo_overlay,
            LOGO_BLEND_ALPHA,
            0,
        )

        # Place the blended image back into the frame
        frame[10 : 10 + self.logo_height, 10 : 10 + self.logo_width] = blended

    def extract_pink(self, frame: MatLike):
        if not self.extracting_pink:
            return

        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        lower_pink = (140, 100, 100)
        upper_pink = (170, 255, 255)
        mask = cv.inRange(hsv, lower_pink, upper_pink)
        frame[:] = cv.bitwise_and(frame, frame, mask=mask)

    def rotate_image(self, frame: MatLike):
        if not self.rotating_image:
            return

        center = (frame.shape[1] // 2, frame.shape[0] // 2)
        M = cv.getRotationMatrix2D(center, 10, 1.0)
        frame[:] = cv.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))

    def threshold_image(self, frame: MatLike):
        if not self.thresholding_image:
            return

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(gray, 128, 255, cv.THRESH_BINARY)
        frame[:] = cv.cvtColor(thresh, cv.COLOR_GRAY2BGR)

    def blur_image(self, frame: MatLike):
        if not self.blurring_image:
            return

        blur_value = self.read_trackbar("Blur")
        frame[:] = cv.GaussianBlur(frame, (0, 0), blur_value)

    def sharpen_image(self, frame: MatLike):
        if not self.sharpening_image:
            return

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        frame[:] = cv.filter2D(frame, -1, kernel)

    def sobel_x_image(self, frame: MatLike):
        if not self.sobel_x:
            return

        ksize = self.read_trackbar("Sobel X kernel size")
        if ksize % 2 == 0:
            ksize += 1  # Kernel size must be odd
        sobelx = cv.Sobel(frame, cv.CV_64F, 1, 0, ksize=ksize)
        frame[:] = cv.convertScaleAbs(sobelx)

    def sobel_y_image(self, frame: MatLike):
        if not self.sobel_y:
            return

        ksize = self.read_trackbar("Sobel Y kernel size")
        if ksize % 2 == 0:
            ksize += 1  # Kernel size must be odd
        sobely = cv.Sobel(frame, cv.CV_64F, 0, 1, ksize=ksize)
        frame[:] = cv.convertScaleAbs(sobely)

    def canny_image(self, frame: MatLike):
        if not self.canny:
            return

        thresh1 = self.read_trackbar("Canny Threshold 1")
        thresh2 = self.read_trackbar("Canny Threshold 2")
        edges = cv.Canny(frame, thresh1, thresh2)
        frame[:] = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)

    def display_4_edges(self, frame: MatLike):
        if not self.displaying_4_edges:
            return

        original = frame.copy()

        # Add a blur to the image to reduce noise
        blurred = cv.GaussianBlur(original, (5, 5), 0)

        # Custom laplacian implementation
        laplacian = self.custom_lapacian(blurred)

        # Custom sobel implementation
        sobelx = self.custom_sobel_x(blurred)

        # Custom sobel implementation
        sobely = self.custom_sobel_y(blurred)

        titles = ["Original", "Laplacian", "Sobel X", "Sobel Y"]
        subframes = [original, laplacian, sobelx, sobely]
        self.mosaic(frame, titles, subframes)

    def custom_lapacian(self, frame: MatLike):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
        laplacian = cv.filter2D(gray, cv.CV_64F, laplacian_kernel)
        scaled = cv.convertScaleAbs(laplacian)
        normalized = cv.normalize(scaled, None, 0, 255, cv.NORM_MINMAX, dtype=cv.CV_8U)
        return cv.cvtColor(normalized, cv.COLOR_GRAY2BGR)

    def custom_sobel_x(self, frame: MatLike):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        sobel_kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_x = cv.filter2D(gray, cv.CV_64F, sobel_kernel_x)
        scaled = cv.convertScaleAbs(sobel_x)
        return cv.cvtColor(scaled, cv.COLOR_GRAY2BGR)

    def custom_sobel_y(self, frame: MatLike):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        sobel_kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        sobel_y = cv.filter2D(gray, cv.CV_64F, sobel_kernel_y)
        scaled = cv.convertScaleAbs(sobel_y)
        return cv.cvtColor(scaled, cv.COLOR_GRAY2BGR)

    def mosaic(self, frame: MatLike, titles: list[str], subframes: list[MatLike]):
        # Make the frame white
        frame[:] = 255

        h, w = frame.shape[:2]
        tile_h = (h - 3 * TILING_BORDER_SIZE) // 2
        tile_w = (w - 3 * TILING_BORDER_SIZE) // 2

        for i in range(2):
            for j in range(2):
                idx = i * 2 + j
                if idx >= len(subframes):
                    continue

                # Resize the subframe
                resized = cv.resize(subframes[idx], (tile_w, tile_h))

                # Calculate the tile position
                y1 = i * (tile_h + TILING_BORDER_SIZE) + TILING_BORDER_SIZE
                y2 = y1 + tile_h
                x1 = j * (tile_w + TILING_BORDER_SIZE) + TILING_BORDER_SIZE
                x2 = x1 + tile_w

                # Place the subframe into the main frame
                frame[y1:y2, x1:x2] = resized

                # Add the title in bottom left corner
                cv.putText(
                    frame,
                    titles[idx],
                    (x1 + 10, y2 - 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA,
                )

    def detect_harris_corners(self, img: MatLike):
        if not self.detecting_harris:
            return

        # Convert the image to grayscale
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Apply the Harris corner detection
        dst = cv.cornerHarris(gray, blockSize=4, ksize=7, k=0.04)

        # Threshold corners for visualization
        corner_coords = np.argwhere(dst > 0.20 * dst.max())

        # Draw red pluses at corner locations
        for coord in corner_coords:
            y, x = coord[0], coord[1]
            size = 8  # Size of the plus sign
            cv.line(img, (x - size, y), (x + size, y), (0, 0, 255), 1)
            cv.line(img, (x, y - size), (x, y + size), (0, 0, 255), 1)

    def detect_sift_corners(self, img: MatLike):
        if not self.detecting_sift:
            return

        # Convert the image to grayscale
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Create a SIFT detector
        sift = cv.SIFT_create(
            nfeatures=0,
            nOctaveLayers=6,
            contrastThreshold=0.15,
            edgeThreshold=7,
            sigma=1.6,
        )

        keypoints = sift.detect(gray, None)

        # Draw the keypoints on the image as green pluses with circles
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            size = int(kp.size)

            # Draw circle around keypoint
            cv.circle(img, (x, y), size, (0, 255, 0), 1)

            # Draw plus sign
            cv.line(img, (x - size // 2, y), (x + size // 2, y), (0, 255, 0), 1)
            cv.line(img, (x, y - size // 2), (x, y + size // 2), (0, 255, 0), 1)

    def detect_book(self, frame: MatLike):
        if not self.detecting_book:
            return

        # Convert the input image to grayscale and compute keypoints/descriptors
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        frame_kps, frame_des = self.kp_detector.detectAndCompute(gray, None)

        # Match descriptors using keypoint matcher
        matches = self.kp_matcher.knnMatch(self.book_des, frame_des, k=2)

        # Apply Lowe's ratio test to filter good matches
        good_matches = []
        for m, n in matches:
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)

        # If there aren't enough good matches, erase the list of matches
        if len(good_matches) < 10:
            good_matches = []

        # Draw the matches
        img_matches = cv.drawMatches(
            self.book_img,
            self.book_kps,
            frame,
            frame_kps,
            good_matches,
            None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        frame[:] = cv.resize(img_matches, (frame.shape[1], frame.shape[0]))

    def save_image(self, frame: MatLike, flash=True):
        self.existing_images += 1
        cv.imwrite(
            os.path.join(self.output_dir, f"img_{self.existing_images}.jpg"), frame
        )
        print(f"Image captured and saved as 'img_{self.existing_images}.jpg'")

        # Trigger screen flash
        if flash:
            self.flash_frames_remain = int(SCREEN_FLASH_PERIOD * UPDATE_RATE)

    def add_img_to_pano(self, frame: MatLike):
        self.pano_imgs.append(frame.copy())
        print(f"Captured image for panorama stitching (total: {len(self.pano_imgs)})")

        # Trigger screen flash
        self.flash_frames_remain = int(SCREEN_FLASH_PERIOD * UPDATE_RATE)

    def save_pano(self):
        if not self.pano_imgs:
            print("No images to stitch into panorama.")
            return

        if len(self.pano_imgs) < 2:
            print("Need at least 2 images to stitch a panorama.")
            return

        status, stitched = self.pano_stitcher.stitch(self.pano_imgs)
        if status == cv.Stitcher_OK:
            print("Panorama stitched successfully.")
            self.save_image(stitched, flash=False)
        else:
            print("Failed to stitch panorama.")
        self.pano_imgs.clear()

    def create_video_file(self, filename: str, frame_rate_divisor=1):
        fourcc = cv.VideoWriter_fourcc(*"MJPG")
        return cv.VideoWriter(
            os.path.join(self.output_dir, filename),
            fourcc,
            UPDATE_RATE // frame_rate_divisor,
            (
                int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH) + 2 * self.border_thickness),
                int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT) + 2 * self.border_thickness),
            ),
        )

    def start_taking_video(self):
        # Create a VideoWriter object using the current frame size
        self.existing_videos += 1
        self.out = self.create_video_file(f"video_{self.existing_videos}.avi")

        if not self.out.isOpened():
            print("Failed to open video writer")
            self.taking_video = False
            return

        print(f"Started recording video 'video_{self.existing_videos}.avi'")

    def add_frame_to_video(self, frame: MatLike):
        self.out.write(frame)

    def stop_taking_video(self):
        self.out.release()
        print(f"Video saved as 'video_{self.existing_videos}.avi'")

    def start_taking_hdr_video(self):
        self.recording_hdr_video.set()
        self.existing_videos += 1

        # Switch to manual exposure mode so that we can set specific exposures for HDR
        # Start with the lowest exposure
        self.cap.set(cv.CAP_PROP_AUTO_EXPOSURE, 1)
        self.cap.set(cv.CAP_PROP_EXPOSURE, EXPOSURE_VALUES["low"])
        self.cap.set(cv.CAP_PROP_GAIN, HDR_GAIN)

        for _ in range(SETTLE_FRAMES):
            self.cap.read()  # Discard frames to let the new exposure settle

        # Spawn an individual thread for each exposure level
        for name, exposure_value in EXPOSURE_VALUES.items():
            thread = Thread(
                target=self.record_hdr_exposure,
                args=(name, exposure_value),
            )
            thread.start()
            self.hdr_video_threads.append(thread)
        print("Started recording HDR video")

    def record_hdr_exposure(self, name, exposure_value):
        """Record video for a single exposure level in its own thread."""
        writer = self.create_video_file(
            f"hdr_{name}_{self.existing_videos}.avi",
            frame_rate_divisor=HDR_FRAME_DIV,
        )
        if not writer.isOpened():
            print(f"Failed to create video writer for {name} exposure")
            return

        while self.recording_hdr_video.is_set():
            with self.cap_lock:
                # Set the exposure
                self.cap.set(cv.CAP_PROP_EXPOSURE, exposure_value)

                # Discard frames to let the new exposure settle
                for _ in range(SETTLE_FRAMES):
                    if not self.recording_hdr_video.is_set():
                        break
                    self.cap.read()

                # Capture the actual frame at the correct exposure
                ret, frame = self.cap.read()
                if ret:
                    frame = self.apply_effects(
                        frame
                    )  # Apply effects to the HDR frames as well
                    writer.write(frame)

        writer.release()
        print(f"HDR video '{name}' saved as 'hdr_{name}_{self.existing_videos}.avi'")

    def stop_taking_hdr_video(self):
        self.recording_hdr_video.clear()
        for thread in self.hdr_video_threads:
            thread.join()
        self.hdr_video_threads.clear()

        # Reset camera to default
        self.reset_cam_to_defaults()

        print("Stopped recording HDR video, merging final HDR video...")

        # Load the exposure videos
        exposure_videos: list[cv.VideoCapture] = []
        for exposure in EXPOSURE_VALUES.keys():
            input_path = os.path.join(
                self.output_dir, f"hdr_{exposure}_{self.existing_videos}.avi"
            )
            if os.path.exists(input_path):
                exposure_videos.append(cv.VideoCapture(input_path))

        # Create new video file for the final HDR video
        out = self.create_video_file(
            f"hdr_final_{self.existing_videos}.avi",
            frame_rate_divisor=HDR_FRAME_DIV,
        )

        # Set up the printing variables for the loop
        frame_count = 1
        total_frames = int(exposure_videos[0].get(cv.CAP_PROP_FRAME_COUNT))

        # Loop through the frames, merge them, and write to the output video
        merge_mertens = cv.createMergeMertens()
        while True:
            print(f"Processing frame: {frame_count} of {total_frames}", end="\r")
            frames = []
            for cap in exposure_videos:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)

            if len(frames) != len(EXPOSURE_VALUES):
                break  # Out of frames

            # Merge the frames into a single HDR frame
            hdr_frame = merge_mertens.process(frames)
            hdr_frame_8bit = np.clip(hdr_frame * 255, 0, 255).astype("uint8")

            # Add a HDR watermark to the bottom left corner
            cv.putText(
                hdr_frame_8bit,
                "HDR",
                (15, hdr_frame_8bit.shape[0] - 20),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )

            # Write the HDR frame to the output video
            out.write(hdr_frame_8bit)
            frame_count += 1

        out.release()
        print(f"Processing frame: {total_frames} of {total_frames}")
        print("Final HDR video saved.")

    def reset_cam_to_defaults(self):
        self.cap.set(cv.CAP_PROP_AUTO_EXPOSURE, 3)  # Auto mode
        self.cap.set(cv.CAP_PROP_BRIGHTNESS, 0)
        self.cap.set(cv.CAP_PROP_GAIN, 1)

    def _on_key_press(self, key):
        """Callback for key press events"""
        try:
            key_str = key.char
        except AttributeError:
            # Special keys
            key_str = str(key).replace("Key.", "")

        if key_str:
            self.keys_currently_down.add(key_str)

    def _on_key_release(self, key):
        """Callback for key release events"""
        try:
            key_str = key.char
        except AttributeError:
            # Special keys
            key_str = str(key).replace("Key.", "")

        if key_str and key_str in self.keys_currently_down:
            self.keys_currently_down.remove(key_str)

    def key_pressed(self, key_name):
        """Helper function to detect single key press with debouncing"""
        if key_name in self.keys_currently_down and key_name not in self.keys_pressed:
            self.keys_pressed.add(key_name)
            return True
        elif key_name not in self.keys_currently_down and key_name in self.keys_pressed:
            self.keys_pressed.remove(key_name)
        return False

    def apply_effects(self, frame: MatLike):
        self.apply_zoom(frame)
        self.apply_timestamp(frame)
        self.copy_corner(frame)

        # Add a red border
        frame = cv.copyMakeBorder(
            frame,
            self.border_thickness,
            self.border_thickness,
            self.border_thickness,
            self.border_thickness,
            cv.BORDER_CONSTANT,
            value=[0, 0, 255],
        )

        self.apply_logo(frame)
        self.extract_pink(frame)
        self.rotate_image(frame)
        self.threshold_image(frame)
        self.blur_image(frame)
        self.sharpen_image(frame)
        self.sobel_x_image(frame)
        self.sobel_y_image(frame)
        self.canny_image(frame)
        self.display_4_edges(frame)
        self.detect_harris_corners(frame)
        self.detect_sift_corners(frame)
        self.detect_book(frame)

        return frame

    def update(self):
        start_time = time.time()
        with self.cap_lock:
            ret, frame = self.cap.read()

        if not ret:
            print("Can't receive frame. Exiting ...")
            return False

        # Apply image processing effects based on current state
        frame = self.apply_effects(frame)

        # Process key inputs using keyboard module
        # Keep cv.waitKey(1) for OpenCV event loop
        # This allows the window to be responsive
        cv.waitKey(1)

        # Check for key presses
        if self.key_pressed("c"):
            self.save_image(frame)

        if self.key_pressed("v"):
            self.taking_video = not self.taking_video
            if self.taking_video:
                self.start_taking_video()
            else:
                self.stop_taking_video()

        if self.key_pressed("esc"):
            self.manual_cleanup()
            return False

        if self.key_pressed("e"):
            self.extracting_pink = not self.extracting_pink

        if self.key_pressed("r"):
            self.rotating_image = not self.rotating_image

        if self.key_pressed("t"):
            self.thresholding_image = not self.thresholding_image

        if self.key_pressed("b"):
            self.blurring_image = not self.blurring_image
            self.generate_window()

        if self.key_pressed("s"):
            self.sharpening_image = not self.sharpening_image

        # Check for key combinations (g+x and g+y)
        if ("g" in self.keys_currently_down and self.key_pressed("x")) or (
            self.key_pressed("g") and "x" in self.keys_currently_down
        ):
            self.sobel_x = not self.sobel_x
            self.generate_window()

        if ("g" in self.keys_currently_down and self.key_pressed("y")) or (
            self.key_pressed("g") and "y" in self.keys_currently_down
        ):
            self.sobel_y = not self.sobel_y
            self.generate_window()

        if self.key_pressed("d"):
            self.canny = not self.canny
            self.generate_window()

        if self.key_pressed("4"):
            self.displaying_4_edges = not self.displaying_4_edges

        if self.key_pressed("h"):
            self.detecting_harris = not self.detecting_harris

        if self.key_pressed("f"):
            self.detecting_sift = not self.detecting_sift

        if self.key_pressed("m"):
            self.detecting_book = not self.detecting_book

        if self.key_pressed("p"):
            self.add_img_to_pano(frame)

        if self.key_pressed("o"):
            self.save_pano()

        if self.taking_video:
            self.add_frame_to_video(frame)

        if self.key_pressed("l"):
            if not self.recording_hdr_video.is_set():
                self.start_taking_hdr_video()
            else:
                self.stop_taking_hdr_video()

        # Add the screen flash if there are frames
        # Done at the end so it is only visible to user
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

        self.recording_hdr_video.clear()
        for thread in self.hdr_video_threads:
            thread.join(timeout=1)
        self.hdr_video_threads.clear()

        self.cap.release()
        cv.destroyAllWindows()
        if hasattr(self, "keyboard_listener"):
            self.keyboard_listener.stop()


if __name__ == "__main__":
    photo_booth = PhotoBooth()
    while photo_booth.update():
        pass
