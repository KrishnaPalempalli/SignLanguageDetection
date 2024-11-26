import os
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from random_forest_model import encoding, combine_datasets
from feature_extraction import split_data

# With the below test, we are actually testing a regular case of if the encoding function does actually work correctly if
# we pass in a valid input (list of strings ["A", "B", "C", "A"] and ["B", "C", "A", "B"] representing the names of classes for both y_train and y_test respectively).
# Then we are checking if the output matches with what we expect: the label encoding has the three classes ["A", "B", "C"] and that 
# the encoding for y_train matches [0, 1, 2, 0] and the encoding for y_test matches [1, 2, 0, 1] as we create a unique and ordered integer for each class.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_encoding_valid():
    try:
        y_train = np.array(["A", "B", "C", "A"])
        y_test = np.array(["B", "C", "A", "B"])
        y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
        expected_y_train_encoded = np.array([0, 1, 2, 0])
        expected_y_test_encoded = np.array([1, 2, 0, 1])
        assert list(label_encoding.classes_) == ["A", "B", "C"], "The actual label encoder classes do not match the expected classes"
        assert np.array_equal(y_train_encoded, expected_y_train_encoded), "The actual encoded training labels do not match the expected output"
        assert np.array_equal(y_test_encoded, expected_y_test_encoded), "The actual encoded testing labels do not match the expected output"
        return "test_encoding_valid: PASSED \n"
    except AssertionError as e:
        return f"test_encoding_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing an edge case of if the encoding function does actually work correctly if
# we pass in a valid input (empty list of strings representing the names of classes for both y_train and y_test respectively).
# Then we are checking if the output matches with what we expect: the label encoding has the no classes [] and that 
# the encoding for y_train and y_test matches is of length 0 (no encoding for an empty input).
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_encoding_empty():
    try:
        y_train = np.array([])
        y_test = np.array([])
        y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
        assert list(label_encoding.classes_) == [], "The actual label encoder classes was not empty"
        assert len(y_train_encoded) == 0 and len(y_test_encoded) == 0, "The actual output was not the expected empty encodings"
        return "test_encoding_empty: PASSED \n"
    except AssertionError as e:
        return f"test_encoding_empty: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the combine_datasets function does actually work correctly
# when we pass in valid inputs for both the alphabets and numbers datasets.
# We use two example datasets, each containing features of size 42 (showing the land handmarks) and corresponding labels.
# Alphabets have numbers have 5 features for training and 2 features for testing.
# Then we are checking if the output matches with what we expect: combined x train and y train should have 10 features each
# and combined x test and y test should 4 features each.
# If we pass all the checks/assertions, then we print PASSED; otherwise, we print FAILED with the reason for failure.   
def test_combine_datasets_valid():
    try:
        a_train_x = np.random.rand(5, 42)
        a_train_y = np.array(["A"] * 5)
        a_test_x = np.random.rand(2, 42)
        a_test_y = np.array(["A"] * 2)
        n_train_x = np.random.rand(5, 42)
        n_train_y = np.array(["1"] * 5)
        n_test_x = np.random.rand(2, 42)
        n_test_y = np.array(["1"] * 2)
        with open("a_train_x.pkl", "wb") as f: 
            pickle.dump(a_train_x, f)
        with open("a_train_y.pkl", "wb") as f: 
            pickle.dump(a_train_y, f)
        with open("a_test_x.pkl", "wb") as f: 
            pickle.dump(a_test_x, f)
        with open("a_test_y.pkl", "wb") as f: 
            pickle.dump(a_test_y, f)
        with open("n_train_x.pkl", "wb") as f: 
            pickle.dump(n_train_x, f)
        with open("n_train_y.pkl", "wb") as f: 
            pickle.dump(n_train_y, f)
        with open("n_test_x.pkl", "wb") as f: 
            pickle.dump(n_test_x, f)
        with open("n_test_y.pkl", "wb") as f: 
            pickle.dump(n_test_y, f)
        x_train, y_train, x_test, y_test = combine_datasets("a_train_x.pkl", "a_train_y.pkl", "a_test_x.pkl", "a_test_y.pkl", "n_train_x.pkl", "n_train_y.pkl", "n_test_x.pkl", "n_test_y.pkl")
        assert x_train.shape[0] == 10, "We have a mismatch with the training features count"
        assert x_test.shape[0] == 4, "We have a mismatch with the testing features count"
        assert len(y_train) == 10, "We have a mismatch with the training labels count"
        assert len(y_test) == 4, "We have a mismatch with the testing labels count"
        return "test_combine_datasets_valid: PASSED \n"
    except AssertionError as e:
        return f"test_combine_datasets_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the combine_datasets function does actually work correctly
# when we pass in valid inputs for both the alphabets and numbers datasets.
# We use two example datasets, each containing features of size 42 (showing the land handmarks) and corresponding labels.
# Alphabets have numbers have 0 features for training and 0 features for testing.
# Then we are checking if the output matches with what we expect: combined x train and y train should have 0 features each
# and combined x test and y test should 0 features each.
# If we pass all the checks/assertions, then we print PASSED; otherwise, we print FAILED with the reason for failure.   
def test_combine_datasets_empty():
    try:
        a_train_x = np.array([]).reshape(0, 42)
        a_train_y = np.array([])
        a_test_x = np.array([]).reshape(0, 42)
        a_test_y = np.array([])
        n_train_x = np.array([]).reshape(0, 42)
        n_train_y = np.array([])
        n_test_x = np.array([]).reshape(0, 42)
        n_test_y = np.array([])
        with open("a_train_x.pkl", "wb") as f: 
            pickle.dump(a_train_x, f)
        with open("a_train_y.pkl", "wb") as f: 
            pickle.dump(a_train_y, f)
        with open("a_test_x.pkl", "wb") as f: 
            pickle.dump(a_test_x, f)
        with open("a_test_y.pkl", "wb") as f: 
            pickle.dump(a_test_y, f)
        with open("n_train_x.pkl", "wb") as f: 
            pickle.dump(n_train_x, f)
        with open("n_train_y.pkl", "wb") as f: 
            pickle.dump(n_train_y, f)
        with open("n_test_x.pkl", "wb") as f: 
            pickle.dump(n_test_x, f)
        with open("n_test_y.pkl", "wb") as f: 
            pickle.dump(n_test_y, f)
        x_train, y_train, x_test, y_test = combine_datasets("a_train_x.pkl", "a_train_y.pkl", "a_test_x.pkl", "a_test_y.pkl", "n_train_x.pkl", "n_train_y.pkl", "n_test_x.pkl", "n_test_y.pkl")
        assert x_train.size == 0, "We have a mismatch with the training features count"
        assert x_test.size == 0, "We have a mismatch with the testing features count"
        assert y_train.size == 0, "We have a mismatch with the training labels count"
        assert y_test.size == 0, "We have a mismatch with the testing labels count"
        return "test_combine_datasets_empty: PASSED \n"
    except AssertionError as e:
        return f"test_combine_datasets_empty: FAILED \nReason: {str(e)} \n"

# With the below test case, we aim to test our random forest model and basically the train_and_test_random_forest function.
# Instead of just calling the function because we don't return output for that function, we replicate the code for that function 
# in the test case below by doing the same code for the Random Forest Model and then getting the predictions and checking the accuracy score.
# So we have a dummy test set, where it has only one class with 20 images of the sign A only. We want to see if we create the training and testing
# sets from this and pass these along with the encodings into the Random Forest Model, we should see overfitting, where the model should just get 
# 100% accuracy on the test set because of overfitting. So every test case should be the correct prediction.
# If we pass all the checks/assertions, then we print PASSED; otherwise, we print FAILED with the reason for failure.   
def test_random_forest_overfitting():
    try:
        test_dataset_path = '/Users/krishnapalempalli/Downloads/random_forest_test_dataset'
        split_data(test_dataset_path)
        for file in ["train_data_x.pkl", "train_data_y.pkl", "test_data_x.pkl", "test_data_y.pkl"]:
            assert os.path.exists(file), f"Expected file '{file}' was not created."
        with open("train_data_x.pkl", "rb") as f:
            x_tr = pickle.load(f)
        with open("train_data_y.pkl", "rb") as f:
            y_tr = pickle.load(f)
        with open("test_data_x.pkl", "rb") as f:
            x_te = pickle.load(f)
        with open("test_data_y.pkl", "rb") as f:
            y_te = pickle.load(f)
        x_train = np.array(x_tr) 
        y_train = np.array(y_tr)
        x_test = np.array(x_te)
        y_test = np.array(y_te)
        y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
        random_forest_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        random_forest_model.fit(x_train, y_train_encoded)
        predictions = random_forest_model.predict(x_test)
        accuracy = accuracy_score(y_test_encoded, predictions)
        assert accuracy == 1.0, "We expected our model to overfit, but it didn't"
        return "test_random_forest_overfitting: PASSED \n"
    except AssertionError as e:
        return f"test_random_forest_overfitting: FAILED \nReason: {str(e)} \n"

# With the below test case, we aim to test our random forest model and basically the train_and_test_random_forest function.
# Instead of just calling the function because we don't return output for that function, we replicate the code for that function 
# in the test case below by doing the same code for the Random Forest Model and then getting the predictions.
# So we have a dummy test set, where it has only one class with 20 images of the sign A only. We want to see if we create the training and testing
# sets from this and pass these along with the encodings into the Random Forest Model, we wanted to esnure that the output is valid. We wanted to 
# make sure the output has the same number of predictions as the number of images in the test set and the labels in the predictions
# are not out of distribution labels. If we pass all the checks/assertions, then we print PASSED; otherwise, we print FAILED with the reason for failure.   
def test_random_forest_output_valid():
    try:
        test_dataset_path = '/Users/krishnapalempalli/Downloads/random_forest_test_dataset'
        split_data(test_dataset_path)
        for file in ["train_data_x.pkl", "train_data_y.pkl", "test_data_x.pkl", "test_data_y.pkl"]:
            assert os.path.exists(file), f"Expected file '{file}' was not created."
        with open("train_data_x.pkl", "rb") as f:
            x_tr = pickle.load(f)
        with open("train_data_y.pkl", "rb") as f:
            y_tr = pickle.load(f)
        with open("test_data_x.pkl", "rb") as f:
            x_te = pickle.load(f)
        with open("test_data_y.pkl", "rb") as f:
            y_te = pickle.load(f)
        x_train = np.array(x_tr) 
        y_train = np.array(y_tr)
        x_test = np.array(x_te)
        y_test = np.array(y_te)
        y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
        random_forest_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        random_forest_model.fit(x_train, y_train_encoded)
        predictions = random_forest_model.predict(x_test)
        assert len(predictions) == len(x_test), f"We expected the number of predictions ({len(predictions)}) to match the actual number of test images ({len(x_test)})."
        assert set(predictions).issubset(set(y_train_encoded)), "The predictions incorrectly contain values not part of the classes for our training data."
        return "test_random_forest_output_valid: PASSED \n"
    except AssertionError as e:
        return f"test_random_forest_output_valid: FAILED \nReason: {str(e)} \n"

# With the below test case, we aim to test our random forest model and basically the train_and_test_random_forest function.
# Instead of just calling the function because we don't return output for that function, we replicate the code for that function 
# in the test case below by doing the same code for the Random Forest Model and then getting the predictions.
# So we have a dummy test set, where it is an empty dataset. With an empty dataset, our model should
# correctly raise an ValueError saying that is not valid. If we pass all the checks/assertions, then we print PASSED; otherwise, we print FAILED with the reason for failure.   
def test_random_forest_output_empty():
    try:
        test_dataset_path = '/Users/krishnapalempalli/Downloads/empty_dataset'
        split_data(test_dataset_path)
        for file in ["train_data_x.pkl", "train_data_y.pkl", "test_data_x.pkl", "test_data_y.pkl"]:
            assert os.path.exists(file), f"Expected file '{file}' was not created."
        with open("train_data_x.pkl", "rb") as f:
            x_tr = pickle.load(f)
        with open("train_data_y.pkl", "rb") as f:
            y_tr = pickle.load(f)
        with open("test_data_x.pkl", "rb") as f:
            x_te = pickle.load(f)
        with open("test_data_y.pkl", "rb") as f:
            y_te = pickle.load(f)
        x_train = np.array(x_tr) 
        y_train = np.array(y_tr)
        x_test = np.array(x_te)
        y_test = np.array(y_te)
        y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
        random_forest_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
        random_forest_model.fit(x_train, y_train_encoded)
        return "test_random_forest_output_empty: FAILED \nReason: Model training should have raised an error/exception, but somehow succeeded with an empty dataset. \n"
    except ValueError:
        return "test_random_forest_output_empty: PASSED \n"

# We run all the tests and save all the results in the random_forest_test_results.txt file to view the results later as well.
if __name__ == "__main__":
    result_file = "random_forest_test_results.txt"
    results = []
    results.append(test_encoding_valid())
    results.append(test_encoding_empty())
    results.append(test_combine_datasets_valid())
    results.append(test_combine_datasets_empty())
    results.append(test_random_forest_overfitting())
    results.append(test_random_forest_output_valid())
    results.append(test_random_forest_output_empty())

    with open(result_file, "w") as f:
        f.writelines(results)
    
    print(f"We saved test results to {result_file}")