import tensorflow as tf
import cv2 as cv
import numpy as np

# Load the model from previous training
model = tf.keras.models.load_model("digits_model.h5")


def preprocess(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Take the center square of the image
    h, w = gray.shape
    roi_size = int(min(h, w) * 0.7)
    x0 = (w - roi_size) // 2
    y0 = (h - roi_size) // 2
    roi = gray[y0 : y0 + roi_size, x0 : x0 + roi_size]

    # Threshold the image to get a binary image of the digit.
    # MNIST digits are white on black, so use THRESH_BINARY_INV.
    thresh = cv.adaptiveThreshold(
        roi, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2
    )

    # Resize to 28x28 (model input size)
    thresh = cv.resize(thresh, (28, 28), interpolation=cv.INTER_AREA)

    # Normalize to [0, 1] and add channel dimension
    img_array = thresh.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, thresh


# Open the webcam and capture an image
cv.namedWindow("Model Input")
cv.namedWindow("Digit Detector")
cam = cv.VideoCapture(0)
if not cam.isOpened():
    print("Unable to open camera")
    exit()

while True:
    ret, img = cam.read()
    if not ret:
        print("Failed to capture image")
        break

    img_array, model_input_preview = preprocess(img)

    if img_array is None:
        continue

    outputs = model(img_array, training=False)[0]
    score = tf.nn.softmax(outputs).numpy()

    confidence = float(np.max(score))
    predicted_class = int(np.argmax(score))

    if confidence > 0.35:
        text = f"{predicted_class}: {100 * confidence:.2f}%"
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

    cv.imshow("Model Input", model_input_preview)
    cv.imshow("Digit Detector", img)

    key = cv.waitKey(1) & 0xFF
    if key == 27 or key == ord("q"):  # ESC or 'q' to quit
        break

cv.destroyAllWindows()
cam.release()
