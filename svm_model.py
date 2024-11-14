import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler


class LinearSVM:
    def __init__(self, learning_rate=0.001, reg_param=0.05, n_iters=1000):
        self.lr = learning_rate
        self.reg_param = reg_param  # this is the regularization parameter
        self.n_iters = n_iters
        self.w = None
        self.bias = 0

    def fit(self, X, y):
        """
        Trains the binary SVM using gradient descent. This function updates the weight vector
        and bias by iteratively applying gradient descent based on the hinge loss.

        Parameters:
        - X (numpy.ndarray): the training features (shape: [n_samples, n_features])
        - y (numpy.ndarray): the binary class labels
        """
        y_trans = np.where(
            y <= 0, -1, 1
        )  # Transforms the labels: {0, 1} -> {-1, 1} to line up with SVM hinge loss requirements
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        # self.bias = 0

        # The loop iterates through the dataset for the specified number of iterations
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                if y_trans[idx] * (np.dot(x_i, self.w) - self.bias) >= 1:
                    # If the margin condition is satisfied we apply regularization to the weights
                    dw = 2 * self.reg_param * self.w
                    self.w -= self.lr * dw
                else:
                    # If the margin is violated we update both weights and bias
                    dw = 2 * self.reg_param * self.w - np.dot(x_i, y_trans[idx]) * x_i
                    db = y_trans[idx]
                    # then applies gradient descent to update weights and bias
                    self.w -= self.lr * dw
                    self.bias -= self.lr * db

    def decision_function(self, X):
        """Computes the decision score for predictions."""
        return np.dot(X, self.w) - self.bias


class LinearSVM_OVR:
    def __init__(self, learning_rate=0.0001, reg_param=0.05, n_iters=1000):
        self.lr = learning_rate
        self.reg_param = reg_param
        self.n_iters = n_iters
        self.classes_ = None
        self.models = {}  # This stores one binary classifier per class

    def fit(self, X, y):
        """Trains one binary SVM per class."""
        # This identifies the unique class labels in the dataset
        unique_classes = np.unique(y)
        # we train one binary classifier per class
        for label in unique_classes:
            print(f"Training classifier for class {label}")
            y_binary = np.where(
                y == label, 1, -1
            )  # This step transforms the labels so that the current class gets labeled as 1 and all other classes as -1. This allows the binary SVM to classify only the relevant class for each iteration.
            svm = LinearSVM(self.lr, self.reg_param, self.n_iters)
            svm.fit(X, y_binary)
            self.models[label] = (
                svm  # we store the trained SVM in the models dictionary
            )

    def predict(self, X):
        """Predicts the class with the highest decision score.
        For each input sample, this method computes the decision score for all
         trained binary SVMs."""
        predictions = {}
        for cls, svm in self.models.items():
            pred = svm.decision_function(
                X
            )  # we use the trained binary SVM to compute the decision function on input data
            predictions[cls] = pred
        # it returns the class with the highest decision function value
        predictions = np.array([predictions[cls] for cls in sorted(self.models)])
        return np.argmax(predictions, axis=0)


def run_train_svm():
    """
    Main function to load data, train the SVM, and evaluate its performance.
    """
    with open("svm_data.pkl", "rb") as f:
        X, labels_encoded, le, scaler = pickle.load(f)
    print("data processed loaded from svm_data.pkl")

    # this splits data into training and testing sets for 80 20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels_encoded, test_size=0.2, random_state=42, stratify=labels_encoded
    )

    svm = LinearSVM_OVR(learning_rate=0.001, reg_param=0.01, n_iters=10)
    svm.fit(X_train, y_train)

    y_pred = svm.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"Model accuracy on test set: {accuracy * 100:.2f}%")

    report = classification_report(y_test, y_pred, target_names=le.classes_)
    print("Classification Report:")
    print(report)

    with open("svm_results.txt", "w") as file:
        file.write("Model Accuracy: " + str(round(accuracy, 2)) + "%\n\n")
        file.write("Classification Report:\n")
        file.write(report)

    print("Results saved to svm_results.txt")


if __name__ == "__main__":
    run_train_svm()
