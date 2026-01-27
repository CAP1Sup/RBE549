import atexit
import os
import time

import cv2 as cv

UPDATE_RATE = 30.0  # in Hz


def do_nothing(x):
    pass


class PhotoBooth:
    def __init__(self):
        self.taking_video = False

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
                if f.startswith("video_") and f.endswith(".mp4")
            ]
        )

        cv.namedWindow("PhotoBooth")
        self.cap = cv.VideoCapture(0)
        if not self.cap.isOpened():
            print("Unable to open camera")
            exit()

        atexit.register(self.auto_cleanup)

        # Pull a frame
        ret, frame = self.cap.read()

        if not ret:
            print("Can't receive frame. Exiting ...")
            exit()

        # Calculate timestamp values
        self.font_scale = frame.shape[1] / 1280  # Scale based on frame width
        timestamp = time.strftime("%Y/%m/%d %H:%M")
        self.text_size = cv.getTextSize(
            timestamp, cv.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
        )[0]
        self.text_x = frame.shape[1] - self.text_size[0] - 10
        self.text_y = frame.shape[0] - 10

        # Add zoom trackbar
        cv.createTrackbar("Zoom", "PhotoBooth", 1, 100, do_nothing)

    def save_image(self, frame):
        self.existing_images += 1
        cv.imwrite(
            os.path.join(self.output_dir, f"img_{self.existing_images}.jpg"), frame
        )
        print(f"Image captured and saved as 'img_{self.existing_images}.jpg'")

    def start_taking_video(self, frame):
        # Create a VideoWriter object using the current frame size
        self.existing_videos += 1
        height, width = frame.shape[:2]
        fourcc = cv.VideoWriter_fourcc(*"MJPG")
        self.out = cv.VideoWriter(
            os.path.join(self.output_dir, f"video_{self.existing_videos}.mp4"),
            fourcc,
            UPDATE_RATE,
            (width, height),
        )

        if not self.out.isOpened():
            print("Failed to open video writer")
            self.taking_video = False
            return

        print(f"Started recording video 'video_{self.existing_videos}.mp4'")

    def add_frame_to_video(self, frame):
        self.out.write(frame)

    def stop_taking_video(self):
        self.out.release()
        print(f"Video saved as 'video_{self.existing_videos}.mp4'")

    def update(self):
        start_time = time.time()
        ret, frame = self.cap.read()

        if not ret:
            print("Can't receive frame. Exiting ...")
            return False

        # Apply zoom based on trackbar position
        zoom_level = (cv.getTrackbarPos("Zoom", "PhotoBooth") + 9) / 10.0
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
            frame = frame[y1:y2, x1:x2]
            frame = cv.resize(frame, old_size)

        # Add a date and time stamp in the bottom right corner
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

        # Check if window was closed
        try:
            if cv.getWindowProperty("PhotoBooth", cv.WND_PROP_VISIBLE) < 1:
                self.manual_cleanup()
                return False
        except cv.error:
            # Window was destroyed
            self.manual_cleanup()
            return False

        # Display the resulting frame
        cv.imshow("PhotoBooth", frame)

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
        cv.destroyAllWindows()


if __name__ == "__main__":
    photo_booth = PhotoBooth()
    while photo_booth.update():
        pass
