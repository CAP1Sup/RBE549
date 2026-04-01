import tensorflow as tf
from datetime import datetime
from tensorflow.keras.optimizers import *
import matplotlib.pyplot as plt

# Settings
OPTIMIZER = Adamax()
EPOCHS = 20

# Load the dataset
mnist = tf.keras.datasets.mnist

# Split the dataset into training and test sets, and normalize the pixel values to be between 0 and 1
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build the model
model = tf.keras.models.Sequential(
    [
        tf.keras.layers.Conv2D(
            64, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)
        ),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10),
    ]
)

# Create a loss function
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Compile the model
model.compile(optimizer=OPTIMIZER, loss=loss_fn, metrics=["accuracy"])

# Define the Keras TensorBoard callback
logdir = f"logs/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir)

# Train the model
model.fit(x_train, y_train, epochs=EPOCHS, callbacks=[tensorboard_callback])

# Test the model
loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
print(f"Test loss: {loss:.4f}, Test accuracy: {accuracy:.4f}")

# Save the model for later use
model.save("digits_model.h5")
