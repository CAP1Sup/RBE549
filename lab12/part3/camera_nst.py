import os

# Load compressed models from tensorflow_hub
# Must be done before importing tensorflow_hub
os.environ["TFHUB_MODEL_LOAD_FORMAT"] = "COMPRESSED"

import cv2 as cv
import numpy as np
import requests
import tensorflow as tf
import tensorflow_hub as hub

IMG_NAME = "starry_night.jpg"
STYLE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/960px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"


if not os.path.exists(IMG_NAME):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(STYLE_URL, headers=headers)

    if response.status_code == 200:
        with open(IMG_NAME, "wb") as f:
            f.write(response.content)
        print("Style image download successful")
    else:
        print(f"Failed to download style image: {response.status_code}")
        exit(1)

hub_model = hub.load(
    "https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2"
)


def load_img(img_path):
    max_dim = 512
    img = tf.io.read_file(img_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)

    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim

    new_shape = tf.cast(shape * scale, tf.int32)

    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img


def img_to_tensor(img: np.ndarray) -> tf.Tensor:
    img = tf.convert_to_tensor(img, dtype=tf.float32)
    img = img / 255.0  # Normalize to [0, 1]
    img = tf.expand_dims(img, axis=0)  # Add batch dimension
    return img


def tensor_to_image(tensor):
    tensor = tensor * 255
    tensor = np.array(tensor, dtype=np.uint8)
    if np.ndim(tensor) > 3:
        assert tensor.shape[0] == 1
        tensor = tensor[0]

    # Convert RGB to BGR for OpenCV
    tensor = cv.cvtColor(tensor, cv.COLOR_RGB2BGR)
    return tensor


def stylize_image(content_image, style_image):
    # Downsize for performance, then upsize back to original dimensions
    orig_shape = tf.shape(content_image)[1:3]
    content_image = tf.image.resize(content_image, (256, 256))

    stylized_image = hub_model(tf.constant(content_image), tf.constant(style_image))[0]

    return tf.image.resize(stylized_image, orig_shape)


if __name__ == "__main__":
    style_image = load_img(IMG_NAME)
    cam = cv.VideoCapture(0)
    cv.namedWindow("Stylized Webcam Feed")

    while True:
        ret, img = cam.read()
        if not ret:
            print("Failed to capture image")
            break

        content_image = img_to_tensor(img)
        stylized_image = stylize_image(content_image, style_image)
        cv.imshow("Stylized Webcam Feed", tensor_to_image(stylized_image))

        if cv.waitKey(1) in [ord("q"), 27]:  # Quit on 'q' or 'Esc'
            break
