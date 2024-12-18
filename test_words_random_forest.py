import numpy as np
import cv2

# We import all the non-trivial functions in words_random_forest.py to test them here 
# for correctness in the Software Engineering Style
from words_random_forest import get_hand_coordinates, process_video, extract_features_from_videos, encoding, train_and_test_random_forest

# We create a class which represents a dummy point with x and y values/fields that we can 
# use to test the below functions wherever we need a dummy point
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

# With the below function, we create a dummy video like we want. So we pass in an image (its path) that
# we want to be repeated for a certain number of frames (num_frames) at a certain rate to create a video,
# and then save that video at the specified video_path.
def create_dummy_video(image_path, video_path, num_frames=3, rate=10):
    # We get the image and its dimensions to be able to set the frame and its dimensions for the video
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: we couldn't load the image at {image_path}")
        return
    height, width, _ = image.shape

    # We define the format of the video to be .mp4 and create a VideoWriter object to actually create a video
    # by basically writing/adding the image as the inidvidual frame for num_frame times and then releasing and saving the video at the video_path
    format = cv2.VideoWriter_fourcc(*'mp4v')
    created_video = cv2.VideoWriter(video_path, format, rate, (width, height))
    for _ in range(num_frames):
        created_video.write(image)
    created_video.release()
    print(f"We saved the video at {video_path}")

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

# With the below test, we are actually testing if the process_video function does actually work correctly
# if the input is valid (regular case). So the input is valid video, here specifically a video of the hand sign representing 
# the sign A, and the class label being A. Then we are checking if the function does return the expected output, which are the class label
# passed in as input without any modifications and the actual size of the features to be 42 as we have 21 landmarks * 2 coordinates each 
# and the features extracted as numpy array representing the hand landmarks. If we pass all the checks/assertions, 
# then we print PASSED, otherwise print FAILED and the reason for failure.   
def test_process_video_valid():
    try:
        video_path = "/Users/krishnapalempalli/Downloads/SL/a/01610.mp4"
        class_label = "A"
        output = process_video(video_path, class_label)
        assert output is not None, "We expected a non-None output for a valid video"
        label, features = output
        assert label == class_label, f"We expected the actual output to have class label '{class_label}', but we got '{label}'"
        assert isinstance(features, np.ndarray), "Actual features output is not a numpy array"
        assert features.size == 42, f"We expected actual features size to be 42, but we got {features.size}"
        return "test_process_video_valid: PASSED \n"
    except AssertionError as e:
        return f"test_process_video_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the process_video function does actually work correctly
# if the video contains no hand signs (edge case). So we create a dummy video using the image that corresponds to nothing label
# from our alphabets dataset, and make it into video by repeating this image for 3 frames, creating the dummy video. We 
# pass this video to the process_video function using the path of the video created. Then we are checking if the output matches with what we expect: 
# None as there are no hands/features in the video. If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_process_video_no_hand():
    image_path = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy/nothing/nothing1.jpg'
    video_path = '/Users/krishnapalempalli/Downloads/nothing_video.mp4'
    create_dummy_video(image_path, video_path, num_frames=3, rate=10)
    try:
        class_label = "nothing"
        output = process_video(video_path, class_label)
        assert output is None, "We actually expected the output to be None for a video with no hand signs in it"
        return "test_process_video_no_hand: PASSED \n"
    except AssertionError as e:
        return f"test_process_video_no_hand: FAILED \nReason: {str(e)} \n"
    
# With the below test, we are actually testing if the process_video function does actually work correctly
# in the edge case of if we pass in an invalid path (either an incorrect or non-existent path) for the video file. 
# In our function, we catch this error and return None. So with this test case, we are checking if the output actually 
# matches with what we expect: None. If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_process_video_invalid():
    try:
        video_path = "/content/sample_data/non_existent_video.mp4"
        class_label = "A"
        output = process_video(video_path, class_label)
        assert output is None, "We actually expected the output to be None for a video with an invalid path"
        return "test_process_video_invalid_path: PASSED \n"
    except AssertionError as e:
        return f"test_process_video_invalid_path: FAILED \nReason: {str(e)} \n"
    

# With the below test, we are actually testing if the extract_features_from_videos function does actually work correctly
# if we pass in a valid dataset path containing videos for one class (regular case). So our input is basically the entire words dataset that we have been 
# using and then we limit the max_classes to be 1. Then we are checking if the output matches with what we expect: 
# valid numpy arrays for features_data and labels_data with non-zero size, specifically with a size of 210 elements (5 videos * 42 coordinates) and 5 label elements.
# We also check if the features are all of size 42, because each video should have a valid hand sign and we get 42 coordinates for the hand sign.
# We also check if all the labels are actually 'a' because max_classes=1 means we should jsut look at the first word in the dataset (so which is 'a').
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_extract_features_from_videos_valid():
    try:
        data_path = "/Users/krishnapalempalli/Downloads/SL"
        features_data, labels_data = extract_features_from_videos(data_path, max_num_classes=1)
        assert features_data.size > 0 and labels_data.size > 0, "We expected a non-empty output/arrays for a valid video dataset with several videos for one class/word"
        assert features_data.size == (42*5) and labels_data.size == 5, f"We expected output/arrays size to be (42*5)=210 and 5 because we should have extracted five feature vectors, each with 42 coordinates, and five labels for the five videos corresponding to class 'a' in our words dataset, but got {features_data.size} and {labels_data.size} respectively"
        assert features_data.shape[1] == 42, f"We expected actual features size to be 42, but we got {features_data.shape[1]}"
        assert np.array_equal(labels_data, np.array(['a', 'a', 'a', 'a', 'a'])), f"We expected all the actual labels to be 'a' as that is the first word in our words dataset, but we got {labels_data}"
        return "test_extract_features_from_videos_valid: PASSED \n"
    except AssertionError as e:
        return f"test_extract_features_from_videos_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing if the extract_features_from_videos function does actually work correctly
# if we pass in an empty dataset with no videos (edge case). Then we are checking if the output matches with what we expect: 
# empty feature_data and label_data arrays as there are no videos. If we pass all the checks/assertions, then we print PASSED, 
# otherwise print FAILED and the reason for failure.
def test_extract_features_from_videos_empty():
    try:
        dataset_path = "/Users/krishnapalempalli/Downloads/empty_words_folder"
        features_data, labels_data = extract_features_from_videos(dataset_path)
        assert features_data.size == 0 and labels_data.size == 0, "We expected the output arrays to be of size 0 (empty) for an empty dataset, but they weren't"
        return "test_extract_features_from_videos_empty: PASSED \n"
    except AssertionError as e:
        return f"test_extract_features_from_videos_empty: FAILED \nReason: {str(e)} \n"
    
# With the below test, we are actually testing if the extract_features_from_videos function does actually work correctly
# if we pass in an dataset with 1 video corresponding to nothing - so no hand signs (edge case). So basically we take a copy of the dummy video 
# corresponding to the frames with nothing created for a different test case above, and place that in the subfolder 'nothing' under the path mentioned below.
# Then we are checking if the output matches with what we expect: empty feature_data as there are no hand signs in the vide and label_data.size = 1 as there is one video corresponding to 'nothing'
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_extract_features_from_videos_no_hand():
    try:
        dataset_path = "/Users/krishnapalempalli/Downloads/nothing_word_folder"
        features_data, labels_data = extract_features_from_videos(dataset_path, max_num_classes=1)
        assert features_data.size == 0 and labels_data.size == 1, f"{features_data.size} and {labels_data.size} We expected the output arrays to be of size 0 (empty) for the features vector because the sign corresponding to nothing has no hand shown and the label size should be 1 because the label is nothing"
        assert np.array_equal(labels_data, np.array(['nothing'])), f"We expected the actual label to be 'nothing' as the video corresponds to that, but we got {labels_data}"
        return "test_extract_features_from_videos_no_hand: PASSED \n"
    except AssertionError as e:
        return f"test_extract_features_from_videos_no_hand: FAILED \nReason: {str(e)} \n"
    
# With the below test, we are actually testing a regular case of if the encode_labels function does actually work correctly
# for a valid set of labels (e.g., ["A", "B", "C", "A"]).
# Then we are checking if the output matches with what we expect: encoded labels and the correct label classes.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_encode_labels_valid():
    try:
        y_data = np.array(["A", "B", "C", "A"])
        y_encoded, label_encoder = encoding(y_data)
        expected_encoded = [0, 1, 2, 0]
        assert list(label_encoder.classes_) == ["A", "B", "C"], "The actual label classes do not match the expected classes"
        assert np.array_equal(y_encoded, expected_encoded), f"The actual encoded labels {y_encoded.tolist()} do not match the expected labels {expected_encoded}"
        return "test_encode_labels_valid: PASSED \n"
    except AssertionError as e:
        return f"test_encode_labels_valid: FAILED \nReason: {str(e)} \n"
    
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

# With the below test, we are actually testing an edge case of if the encode_labels function does actually work correctly
# for an empty set of labels.
# Then we are checking if the output matches with what we expect: empty encoded labels and no label classes.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_encode_labels_empty():
    try:
        y_data = np.array([])
        y_encoded, label_encoder = encoding(y_data)
        assert y_encoded.size == 0, "The encoded labels are not empty for an empty input"
        assert len(label_encoder.classes_) == 0, "The label encoder has classes for an empty input"
        return "test_encode_labels_empty: PASSED \n"
    except AssertionError as e:
        return f"test_encode_labels_empty: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing a regular case of if the train_random_forest function does actually work correctly
# if we pass in valid training and testing data with labels.
# Then we are checking if the function trains and tests the model correctly without errors.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_train_random_forest_valid():
    try:
        x_train = np.random.rand(10, 42)
        y_train = np.random.randint(0, 2, size=10)
        x_test = np.random.rand(5, 42)
        y_test = np.random.randint(0, 2, size=5)
        train_and_test_random_forest(x_train, y_train, x_test, y_test, encoding(y_train))
        return "test_train_random_forest_valid: PASSED \n"
    except Exception as e:
        return f"test_train_random_forest_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are actually testing an edge case of if the train_random_forest function does actually work correctly
# if we pass in empty training and testing datasets.
# Then we are checking if the function raises a ValueError as expected.
# If we pass all the checks/assertions, then we print PASSED, otherwise print FAILED and the reason for failure.
def test_train_random_forest_empty():
    try:
        x_train = np.array([]).reshape(0, 42)
        y_train = np.array([])
        x_test = np.array([]).reshape(0, 42)
        y_test = np.array([])
        train_and_test_random_forest(x_train, y_train, x_test, y_test, encoding(y_train))
        return "test_train_random_forest_empty: FAILED \nReason: Function did not raise an error for an empty dataset \n"
    except ValueError:
        return "test_train_random_forest_empty: PASSED \n"

# We run all the tests and print the results and save the results in words_random_forest_test_results.txt for future refernce.
if __name__ == "__main__":
    result_file = "words_random_forest_test_results.txt"
    results = []
    results.append(test_get_hand_coordinates_valid())
    results.append(test_get_hand_coordinates_empty())
    results.append(test_get_hand_coordinates_invalid())
    results.append(test_process_video_valid())
    results.append(test_process_video_no_hand())
    results.append(test_process_video_invalid())
    results.append(test_extract_features_from_videos_valid())
    results.append(test_extract_features_from_videos_empty())
    results.append(test_extract_features_from_videos_no_hand())
    results.append(test_encode_labels_valid())
    results.append(test_encode_labels_empty())
    results.append(test_train_random_forest_valid())
    results.append(test_train_random_forest_empty())

    with open(result_file, "w") as f:
        f.writelines(results)
    
    print(f"We saved test results to {result_file}")
