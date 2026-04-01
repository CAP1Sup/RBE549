import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

# Load the data and convert the letters to numbers
data = np.loadtxt(
    "letter-recognition.data",
    dtype="float32",
    delimiter=",",
    converters={0: lambda ch: ord(ch) - ord("A")},
)

results = []
for train_prop in range(10, 100, 10):
    # Split the dataset
    split_idx = int(train_prop * len(data) / 100)
    train, test = np.split(data, [split_idx], axis=0)

    # Split trainData and testData into features and responses
    responses, trainData = np.hsplit(train, [1])
    labels, testData = np.hsplit(test, [1])

    # Initiate kNN, train it on the training data
    knn = cv.ml.KNearest_create()
    knn.train(trainData, cv.ml.ROW_SAMPLE, responses)

    # Test the kNN with different k values
    accuracies = []
    for k in range(1, 10):
        # Test it with the test data with current k
        ret, result, neighbours, dist = knn.findNearest(testData, k=k)

        # Now we check the accuracy of classification
        # For that, compare the result with test_labels and check which are wrong
        matches = result == labels
        correct = np.count_nonzero(matches)
        accuracy = correct * 100.0 / labels.size
        accuracies.append(accuracy)
        print(
            f"Accuracy for train/test={train_prop}%/{100-train_prop}%, k={k}: {accuracy:.2f}%"
        )
    results.append(accuracies)

# Make a plot of accuracy vs k for different train/test splits
for i, train_prop in enumerate(range(10, 100, 10)):
    plt.plot(range(1, 10), results[i], label=f"Train {train_prop}%")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("KNN Alphabet Accuracy vs k for Different Train/Test Splits")
plt.legend()
plt.savefig("knn_alphabet_k_set_tr_set.png")
plt.show()
