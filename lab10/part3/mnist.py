import tensorflow as tf
from datetime import datetime
from tensorflow.keras.optimizers import *
import matplotlib.pyplot as plt

optimizers = {
    "SGD": SGD(),
    "RMSprop": RMSprop(),
    "Adagrad": Adagrad(),
    "Adadelta": Adadelta(),
    "Adam": Adam(),
    "Adamax": Adamax(),
    "Nadam": Nadam(),
}

# Load the dataset
mnist = tf.keras.datasets.mnist

# Split the dataset into training and test sets, and normalize the pixel values to be between 0 and 1
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build the model
model = tf.keras.models.Sequential(
    [
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10),
    ]
)

# Create a loss function
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Loop through all of the optimizers
losses = []
accuracies = []
for name, optimizer in optimizers.items():
    print(f"Training with optimizer: {name}")
    # Compile the model
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

    # Define the Keras TensorBoard callback.
    logdir = f"logs/basic/{name}_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir)

    # Train the model
    model.fit(x_train, y_train, epochs=5, callbacks=[tensorboard_callback])

    # Save the loss for this optimizer
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    losses.append(loss)
    accuracies.append(accuracy)

# Plot the losses for each optimizer
plt.figure(figsize=(10, 6))
plt.bar(optimizers.keys(), losses)
plt.xlabel("Optimizer")
plt.ylabel("Loss")
plt.title("Basic Model - Loss by Optimizer")
plt.savefig("mnist_optimizer_loss.png")

# Plot the accuracies for each optimizer
plt.figure(figsize=(10, 6))
plt.bar(optimizers.keys(), accuracies)
plt.xlabel("Optimizer")
plt.ylabel("Accuracy")
plt.title("Basic Model - Accuracy by Optimizer")
plt.ylim(min(accuracies) - 0.01, 1)  # Set y-axis limits for better visualization
plt.savefig("mnist_optimizer_accuracy.png")
