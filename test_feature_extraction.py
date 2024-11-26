import os
import numpy as np
import pickle

# We import all the non-trivial functions in feature_extraction.py to test them here 
# for correctness in the Software Engineering Style
from feature_extraction import get_hand_coordinates, process_image, split_data

# We create a class which represents a dummy point with x and y values/fields that we can 
# use to test the below functions wherever we need a dummy point
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

# With the below test, we are actually testing a regular case of if the get_hand_coordinates function does actually extract 
# the x and y values/fields and flatten the hand landmark coordinates into a valid numpy array for a vald input. 
# So the input is a list with 2 Point objects, each with valid x and y values [Point(0.1, 0.2), Point(0.3, 0.4)].
# Then we are checking if the output matches with what we expect: is basically a numpy array of shape (4,) with values as follows: [0.1, 0.2, 0.3, 0.4].
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_get_hand_coordinates_valid():
    try:
        input = [Point(0.1, 0.2), Point(0.3, 0.4)]
        expected_output = [0.1, 0.2, 0.3, 0.4]
        output = get_hand_coordinates(input)
        assert isinstance(output, np.ndarray), "Actual output is not really a numpy array"
        assert output.shape == (4,), f"We expected shape (4,) for the actual output, but we got {output.shape}"
        assert np.allclose(output, expected_output), f"We expected the actual output to be {expected_output}, but we got {output.tolist()}"
        return "test_get_hand_coordinates_valid: PASSED \n"
    except AssertionError as e:
        return f"test_get_hand_coordinates_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the get_hand_coordinates function does actually work correctly
# if the input is just an empty array (edge case). So the input is []. Then we are checking if the output matches with what we expect: is basically an empty numpy array.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_get_hand_coordinates_empty():
    try:
        input = []
        output = get_hand_coordinates(input)
        assert isinstance(output, np.ndarray), "Actual output is not really a numpy array"
        assert output.size == 0, "We expected an the actual output to be an empty array, but we got a non-empty array"
        return "test_get_hand_coordinates_empty: PASSED \n"
    except AssertionError as e:
        return f"test_get_hand_coordinates_empty: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the get_hand_coordinates function does actually work correctly
# if the input is not valid (edge case). So the input is not of the correct format and values. Then we are checking if the function does raise an exception/error as expected.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_get_hand_coordinates_invalid():
    try:
        input = [Point(0.1, 0.2), None]
        get_hand_coordinates(input)
        return "test_get_hand_coordinates_invalid: FAILED \nReason: We actually expected an AttributeError, but no exception/error was raised \n"
    except AttributeError:
        return "test_get_hand_coordinates_invalid: PASSED \n"

# With the below test, we are actually testing if the process_image function does actually work correctly
# if the input is valid (regular case). So the input is valid image, here specifically an image of the hand sign representing 
# alphabet A, and the class label being A. Then we are checking if the function does return the expected output, which are the class label
# passed in as input without any modifications and the actual size of the features to be 42 as we have 21 landmarks * 2 coordinates each 
# and the features extracted as numpy array representing the hand landmarks.If we pass all the checks/assertions, 
# then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_process_image_valid():
    try:
        image_path = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/A/A1.jpg'
        class_label = "A"
        output = process_image(image_path, class_label)
        assert output is not None, "We expected a non-None output for a valid image"
        label, features = output
        assert label == class_label, f"We expected the actual output to have class label '{class_label}', but we got '{label}'"
        assert isinstance(features, np.ndarray), "Actual features output is not a numpy array"
        assert features.size == 42, f"We expected actual features size to be 42, but we got {features.size}"
        return "test_process_image_valid: PASSED \n"
    except AssertionError as e:
        return f"test_process_image_valid: FAILED \nReason: {str(e)} \n"
    
# With the below test, we are actually testing if the process_image function does actually work correctly
# if we run it twice on the same image (regular case) and run it on two completely differet images/hand signs. 
# So the input in the first case is the same image of the same hand sign (alphabet A) being passed in twice. 
# Then we are checking if the function does return the expected output, where the class labels and the features should match exactly for the two images. 
# So the input in the second case is the two different images (two completely different hand signs of A and B) being passed in. 
# Then we are checking if the function does return the expected output, where the class labels and the features shouldn't match exactly for the two images. 
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_process_image_consistency():
    try:
        image_path_1 = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/A/A1.jpg'
        image_path_2 = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/B/B1.jpg'
        class_label_1 = "A"
        class_label_2 = "B"
        output_1 = process_image(image_path_1, class_label_1)
        output_1_repeat = process_image(image_path_1, class_label_1)
        label_1, features_1 = output_1
        label_1_repeat, features_1_repeat = output_1_repeat
        
        assert label_1 == label_1_repeat, f"The returned class labels for the same image are not the same: {label_1} vs {label_1_repeat}"
        assert np.array_equal(features_1, features_1_repeat), "The returned feature outputs for the same image are not the same"
        
        output_2 = process_image(image_path_2, class_label_2)
        _, features_2 = output_2
        
        assert not np.array_equal(features_1, features_2), "The returned feature outputs for two completely different hand signs are unexpectedly the same"
        
        return "test_process_image_consistency: PASSED \n"
    except AssertionError as e:
        return f"test_process_image_consistency: FAILED \nReason: {str(e)} \n"


# With the below test, we are actually testing if the process_image function does actually work correctly
# if the input is just an image with no hand (like some of the images in our datatset) (edge case). So the input is an image with no hand. 
# Then we are checking if the output matches with what we expect: is basically None.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_process_image_no_hand():
    try:
        image_path = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/nothing/nothing1.jpg'
        class_label = "nothing"
        output = process_image(image_path, class_label)
        assert output is None, "We expected the actual output to be None for an image with no detectable hand, but we didn't get None"
        return "test_process_image_no_hand: PASSED \n"
    except AssertionError as e:
        return f"test_process_image_no_hand: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the process_image function does actually work correctly
# if the input is just an invalid image (invalid path) (edge case). So the input is an invalid path image. 
# Then we are checking if the output matches with what we expect: is basically None.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_process_image_invalid():
    try:
        image_path = "/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/none/none1.jpg"
        class_label = "A"
        output = process_image(image_path, class_label)
        assert output is None, "We expected the actual output to be None for an invalid image, but we didn't get None"
        return "test_process_image_invalid: PASSED \n"
    except AssertionError as e:
        return f"test_process_image_invalid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the split_data function does actually work correctly
# if the input is valid (regular case). So the input is a test dataset, which has basically one class (sign for A) with two images. 
# Then we are checking if the output matches with what we expect: the function should process the two images and create the training set
# with one image and testing set with one image (as 0.80*2 = 1.6, and truncate the decimal to 1).
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.     
def test_split_data_valid():
    try:
        test_dataset_path = '/Users/krishnapalempalli/Downloads/testing_dataset'
        split_data(test_dataset_path)
        for file in ["train_data_x.pkl", "train_data_y.pkl", "test_data_x.pkl", "test_data_y.pkl"]:
            assert os.path.exists(file), f"Expected file '{file}' was not created."
        with open("train_data_x.pkl", "rb") as f:
            x_train = pickle.load(f)
        with open("train_data_y.pkl", "rb") as f:
            y_train = pickle.load(f)
        with open("test_data_x.pkl", "rb") as f:
            x_test = pickle.load(f)
        with open("test_data_y.pkl", "rb") as f:
            y_test = pickle.load(f)
        assert len(x_train) == 1 and len(y_train) == 1, "Training data is actually not the right size"
        assert len(x_test) == 1 and len(y_test) == 1, "Testing data is actually not the right size"

        return "test_split_data_valid: PASSED \n"
    except AssertionError as e:
        return f"test_split_data_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the split_data function does actually work correctly
# if the input is not valid (edge case). So the input is of a dataset with no classes. Then we are checking if the function does raise an exception/error as expected.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.      
def test_split_data_invalid():
    try:
        empty_dataset_path = '/Users/krishnapalempalli/Downloads/empty_dataset'
        split_data(empty_dataset_path)

        return "test_split_data_invalid: FAILED \nReason: We actually expected an ValueError, but no exception/error was raised  \n"
    except ValueError as e:
        return "test_split_data_invalid: PASSED \n"

# We run all the tests and save all the results in the feature_extraction_test_results.txt file to view the results later as well.
if __name__ == "__main__":
    result_file = "feature_extraction_test_results.txt"
    results = []
    results.append(test_get_hand_coordinates_valid())
    results.append(test_get_hand_coordinates_empty())
    results.append(test_get_hand_coordinates_invalid())
    results.append(test_process_image_valid())
    results.append(test_process_image_consistency())
    results.append(test_process_image_no_hand())
    results.append(test_process_image_invalid())
    results.append(test_split_data_valid())
    results.append(test_split_data_invalid())

    with open(result_file, "w") as f:
        f.writelines(results)
    
    print(f"We saved test results to {result_file}")