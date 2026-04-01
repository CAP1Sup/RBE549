import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

img = cv.imread("digits.png")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Now we split the image to 5000 cells, each 20x20 size
cells = [np.hsplit(row, 100) for row in np.vsplit(gray, 50)]

# Make it into a Numpy array: its size will be (50,100,20,20)
x = np.array(cells)

results = []
for train_prop in range(10, 100, 10):
    # Prepare training data and test data based on current train_prop
    train = x[:, :train_prop].reshape(-1, 400).astype(np.float32)
    test = x[:, train_prop:100].reshape(-1, 400).astype(np.float32)

    # Create labels for train and test data
    k = np.arange(10)
    train_labels = np.repeat(k, train.shape[0] // 10)[:, np.newaxis]
    test_labels = np.repeat(k, test.shape[0] // 10)[:, np.newaxis]

    # Initiate kNN, train it on the training data
    knn = cv.ml.KNearest_create()
    knn.train(train, cv.ml.ROW_SAMPLE, train_labels)

    # Test the kNN with different k values
    accuracies = []
    for k in range(1, 10):
        # Test it with the test data with current k
        ret, result, neighbours, dist = knn.findNearest(test, k=k)

        # Now we check the accuracy of classification
        # For that, compare the result with test_labels and check which are wrong
        matches = result == test_labels
        correct = np.count_nonzero(matches)
        accuracy = correct * 100.0 / result.size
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
plt.title("KNN Digit Accuracy vs k for Different Train/Test Splits")
plt.legend()
plt.savefig("knn_digits_k_set_tr_set.png")
plt.show()
