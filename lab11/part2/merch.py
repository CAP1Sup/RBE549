import tensorflow as tf
import matplotlib.pyplot as plt
import os

from tensorflow import keras
from tensorflow.keras import layers

# Settings
BATCH_SIZE = 32
VGG_IMG_SHAPE = (224, 224)
INCEPT_IMG_SHAPE = (299, 299)
VAL_SPLIT = 0.3
SEED = 123
LEARNING_RATE = 1e-3


def train(base_model, img_shape, preprocess_input, epochs=20):
    data_dir = os.path.join(os.path.dirname(__file__), "MerchData")

    # Load the dataset and split it into training and validation sets
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=SEED,
        image_size=img_shape,
        batch_size=BATCH_SIZE,
    )
    class_names = train_ds.class_names
    num_classes = len(class_names)

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=img_shape,
        batch_size=BATCH_SIZE,
    )

    # Prefetch the data for performance
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(30 / 224, 30 / 224),
            layers.RandomZoom(0.1),
        ]
    )

    # Freeze the convolutional base
    base_model.trainable = False

    # Create the classification head
    # Global avg pooling reduces feature map to 1D input for the dense layer
    global_average_layer = tf.keras.layers.GlobalAveragePooling2D()
    prediction_layer = tf.keras.layers.Dense(num_classes, activation="softmax")

    # Build the model
    inputs = tf.keras.Input(shape=img_shape + (3,))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = global_average_layer(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = prediction_layer(x)
    model = tf.keras.Model(inputs, outputs)

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    # Train the model
    history = model.fit(train_ds, epochs=epochs, validation_data=val_ds)

    # Plot the training results
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]

    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    plt.figure(figsize=(8, 8))
    ax1 = plt.subplot(2, 1, 1)
    plt.plot(acc, label="Training Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.legend(loc="lower right")
    plt.ylabel("Accuracy")
    plt.ylim([min(plt.ylim()), 1])
    plt.title("Training and Validation Accuracy")
    ax1.xaxis.get_major_locator().set_params(integer=True)

    ax2 = plt.subplot(2, 1, 2)
    plt.plot(loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.legend(loc="upper right")
    plt.ylabel("Cross Entropy")
    plt.ylim([0, max(max(loss), max(val_loss)) * 1.1])
    plt.title("Training and Validation Loss")
    plt.xlabel("epoch")
    ax2.xaxis.get_major_locator().set_params(integer=True)
    plt.suptitle(f"Training {base_model.name} on MerchData", fontsize=16)
    plt.savefig(f"merch_training_{base_model.name}.png")

    # Display four of the validation images along with their predicted and true labels
    plt.figure(figsize=(10, 10))
    for images, labels in val_ds.take(1):
        predictions = model.predict(images)
        predicted_labels = tf.argmax(predictions, axis=1)
        for i in range(4):
            ax = plt.subplot(2, 2, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(
                f"True: {class_names[labels[i]]}\nPred: {class_names[predicted_labels[i]]} - {100 * tf.reduce_max(predictions[i]):.2f}%"
            )
            plt.axis("off")
    plt.suptitle(f"{base_model.name} Predictions on Validation Set", fontsize=16)
    plt.savefig(f"merch_predictions_{base_model.name}.png")


# Load VGG-19 model and pre-processing function
vgg19 = tf.keras.applications.VGG19(include_top=False, input_shape=VGG_IMG_SHAPE + (3,))
preprocess = tf.keras.applications.vgg19.preprocess_input

# Train the model with VGG-19 as the base
train(vgg19, VGG_IMG_SHAPE, preprocess)

# Load InceptionV3 model and pre-processing function
inception = tf.keras.applications.InceptionV3(
    include_top=False, input_shape=INCEPT_IMG_SHAPE + (3,)
)
preprocess = tf.keras.applications.inception_v3.preprocess_input

# Train the model with InceptionV3 as the base
train(inception, INCEPT_IMG_SHAPE, preprocess)
