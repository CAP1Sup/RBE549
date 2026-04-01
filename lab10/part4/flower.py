import tensorflow as tf
import cv2 as cv
import numpy as np
from pathlib import Path

# Load the model from previous training
model = tf.keras.models.load_model("flower_model.h5")

# Load class names saved during training (fallback to known dataset order).
class_names_path = Path("flower_class_names.npy")
class_names = np.load(class_names_path, allow_pickle=False).tolist()

# Open the webcam and capture an image
cv.namedWindow("Flower Power Detector")
cam = cv.VideoCapture(0)
if not cam.isOpened():
    print("Unable to open camera")
    exit()

while True:
    ret, img = cam.read()
    if not ret:
        print("Failed to capture image")
        break

    # Match training input format: convert webcam BGR to RGB, then resize.
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img_resized = cv.resize(img_rgb, (180, 180))
    img_array = tf.cast(img_resized, tf.float32)
    img_array = tf.expand_dims(img_array, 0)  # Create a batch

    outputs = model(img_array, training=False)[0]
    score = tf.nn.softmax(outputs)

    if np.max(score) > 0.5:
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        text = f"{predicted_class}: {confidence:.2f}%"
        cv.putText(
            img,
            text,
            (10, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv.LINE_AA,
        )

    cv.imshow("Flower Power Detector", img)
    if cv.waitKey(1) != -1:  # Purge the event queue to allow the window to update
        break

cv.destroyAllWindows()
cam.release()
