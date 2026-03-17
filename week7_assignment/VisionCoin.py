import atexit
import os

import cv2 as cv
import numpy as np
from cv2.typing import MatLike

COIN_REFS_DIR = "coin_imgs"
COINS = {
    "quarter": 0.25,
    "dime": 0.10,
    "nickel": 0.05,
    "penny": 0.01,
}
CIRCLE_RADIUS_PADDING = 5  # pixels to add
GOOD_MATCH_PROPORTION = 0.60  # Lowe's ratio test threshold
GOOD_MATCH_THRESHOLD = 3  # number of good matches required
CIRCLE_SUBIMG_SIZE = 128  # size to which coin subimages are resized for SIFT


class VisionCoin:
    def __init__(self):
        cv.namedWindow("VisionCoin")
        self.cap = cv.VideoCapture(0, cv.CAP_V4L2)
        if not self.cap.isOpened():
            print("Unable to open camera")
            exit()

        atexit.register(self.auto_cleanup)

        # Initialize the SIFT and FLANN-based matcher
        self.sift = cv.SIFT_create()
        self.flann = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))

        # Load the reference images and compute their descriptors
        self.load_coin_refs()

    def load_coin_refs(self):
        # Find all of the images in the coin_refs directory
        coin_img_dir = os.path.join(os.path.dirname(__file__), COIN_REFS_DIR)
        img_names = [
            f
            for f in os.listdir(coin_img_dir)
            if f.endswith(".jpg") or f.endswith(".png")
        ]
        self.coin_refs = []

        # Process each image
        for img_name in img_names:
            # Determine the coin type based on the filename
            coin = None
            for coin_name in COINS.keys():
                if coin_name in img_name.lower():
                    coin = coin_name
                    break

            if coin is None:
                print(
                    f"Could not determine coin type for image {img_name}, skipping..."
                )
                continue

            # Load the image
            img_path = os.path.join(coin_img_dir, img_name)
            img = cv.imread(img_path)
            if img is None:
                print(f"Could not read image {img_path}, skipping...")
                continue

            img = cv.resize(img, (CIRCLE_SUBIMG_SIZE, CIRCLE_SUBIMG_SIZE))
            img = self.normalize_img(img)

            # Compute SIFT descriptors
            _, des = self.sift.detectAndCompute(img, None)
            if des is None:
                print(
                    f"Could not compute descriptors for image {img_path}, skipping..."
                )
                continue

            # Store the keypoints and descriptors for this coin type
            self.coin_refs.append((coin, des))

    def normalize_img(self, img):
        # Convert to grayscale
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Apply CLAHE for better local contrast under varying lighting
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        equalized = clahe.apply(gray)

        return equalized

    def detect_circles(self, frame: MatLike) -> MatLike:
        # Convert to grayscale
        gray = self.normalize_img(frame)

        # Apply blur to reduce noise
        blurred = cv.medianBlur(gray, 5)

        # Use Hough Circle Transform to detect circles
        circles = cv.HoughCircles(
            blurred,
            cv.HOUGH_GRADIENT_ALT,
            dp=1.5,
            minDist=20,
            param1=270,
            param2=0.70,
            minRadius=15,
            maxRadius=70,
        )

        if circles is not None:
            circles = circles[0, :].astype("int")

        return circles

    def circle_subimg(self, frame: MatLike, circle_params):
        x, y, r = circle_params
        height, width = frame.shape[:2]

        # Clamp the coordinates to be within the frame boundaries
        y_min = max(0, y - r - CIRCLE_RADIUS_PADDING)
        y_max = min(height, y + r + CIRCLE_RADIUS_PADDING)
        x_min = max(0, x - r - CIRCLE_RADIUS_PADDING)
        x_max = min(width, x + r + CIRCLE_RADIUS_PADDING)

        return cv.resize(
            frame[y_min:y_max, x_min:x_max], (CIRCLE_SUBIMG_SIZE, CIRCLE_SUBIMG_SIZE)
        )

    def draw_circles(self, frame: MatLike, circles: MatLike) -> None:
        if circles is None:
            return

        for x, y, r in circles:
            # Draw circle outline
            cv.circle(frame, (x, y), r, (0, 255, 0), 2)

            # Draw center point
            cv.rectangle(frame, (x - 5, y - 5), (x + 5, y + 5), (0, 128, 255), -1)

    def determine_coins(self, frame: MatLike, circles, label=True) -> list[str]:
        coins = []
        if circles is None:
            return coins

        for circle in circles:
            # Try to find the coin within the circle
            subimg = self.circle_subimg(frame, circle)
            coin = self.determine_coin(subimg)
            if coin is None:
                continue

            # Add the coin to the list
            coins.append(coin)
            if not label:
                continue

            # Label the coin on the frame
            x, y, r = circle
            cv.putText(
                frame,
                coin,
                (x - r, y - r - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )

        return coins

    def determine_coin(self, coin_subimg):
        # Normalize the coin subimage
        coin_subimg = self.normalize_img(coin_subimg)

        # Run SIFT on the coin subimage
        _, des = self.sift.detectAndCompute(coin_subimg, None)

        coin = None
        for potential_name, potential_des in self.coin_refs:
            # Match the descriptors to each reference coin
            matches = self.flann.knnMatch(des, potential_des, k=2)

            # Apply ratio test to find good matches
            good_matches = []
            for m, n in matches:
                if m.distance < GOOD_MATCH_PROPORTION * n.distance:
                    good_matches.append(m)

            # If there are enough good matches, we have identified the coin
            if len(good_matches) > GOOD_MATCH_THRESHOLD:
                coin = potential_name
                break

        return coin

    def draw_coin_total(self, frame: MatLike, coins: list[str]) -> None:
        total = sum([COINS[coin] for coin in coins])
        cv.putText(
            frame,
            f"Total: ${total:.2f}",
            (10, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    def update(self):
        ret, frame = self.cap.read()
        if not ret:
            print("Can't receive frame. Exiting ...")
            return False

        # Check for key presses
        key = cv.waitKey(10) & 0xFF
        if key == 27:  # ESC key
            print("ESC pressed, exiting...")
            self.manual_cleanup()
            return False
        elif key == ord("c"):  # 'c' key to take screenshot
            cv.imwrite("screenshot.jpg", frame)
            print("Screenshot saved as screenshot.jpg")

        circles = self.detect_circles(frame)
        coins = self.determine_coins(frame, circles)
        print(
            f"Detected coins: {coins} | Total Value: ${sum([COINS[coin] for coin in coins]):.2f}"
        )

        # Draw circles on the frame
        # Must be done after the detection is finished to
        # avoid interference with the SIFT descriptors
        self.draw_circles(frame, circles)
        self.draw_coin_total(frame, coins)

        # Display the resulting frame
        cv.imshow("VisionCoin", frame)

        return True

    def manual_cleanup(self):
        atexit.unregister(self.auto_cleanup)
        self.auto_cleanup()

    def auto_cleanup(self):
        self.cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    vision_coin = VisionCoin()
    while vision_coin.update():
        pass
