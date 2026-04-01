import tensorflow as tf
from datetime import datetime
from tensorflow.keras.optimizers import *
import matplotlib.pyplot as plt

# Settings
optimizer = Adamax()
epochs = [3, 10, 20, 30, 40, 50]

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
model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

losses = []
accuracies = []
for epoch_num in epochs:
    print(f"Training for {epoch_num} epochs")

    # Clear the model weights before each training run to ensure fair comparison
    model.set_weights(tf.keras.models.clone_model(model).get_weights())

    # Define the Keras TensorBoard callback
    logdir = f"logs/custom/{epoch_num}epochs_" + datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir)

    # Train the model
    model.fit(x_train, y_train, epochs=epoch_num, callbacks=[tensorboard_callback])

    # Test the model
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test loss: {loss:.4f}, Test accuracy: {accuracy:.4f}")
    losses.append(loss)
    accuracies.append(accuracy)


# Plot the losses for each epoch count
plt.figure(figsize=(10, 6))
plt.bar(epochs, losses)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Custom Model - Loss by Epochs")
plt.savefig("mnist_custom_optimizer_loss.png")

# Plot the accuracies for each epoch count
plt.figure(figsize=(10, 6))
plt.bar(epochs, accuracies)
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Custom Model - Accuracy by Epochs")
plt.ylim(min(accuracies) - 0.01, 1)  # Set y-axis limits for better visualization
plt.savefig("mnist_custom_optimizer_accuracy.png")
