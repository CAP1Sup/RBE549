import os

import cv2 as cv

OUTPUT_DIR = "orig_imgs"

if __name__ == "__main__":
    cap = cv.VideoCapture(0, cv.CAP_V4L2)
    counter = len(
        [
            f
            for f in os.listdir(OUTPUT_DIR)
            if f.startswith("img_") and f.endswith(".jpg")
        ]
    )

    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()

        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        # Display the resulting frame
        cv.imshow("Camera", frame)
        key = cv.waitKey(1)
        if key == ord("c"):
            cv.imwrite(f"{OUTPUT_DIR}/img_{counter}.jpg", frame)
            counter += 1
        elif key == ord("q"):
            break

    # When everything done, release the capture
    cap.release()
    cv.destroyAllWindows()
