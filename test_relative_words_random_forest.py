import numpy as np
import os
# We import all the non-trivial functions in relative_words_random_forest.py to test them here 
# for correctness in the Software Engineering Style (all the other functions in that file are very similar to the ones in 
# words_random_forest.py or they are trivial, so we are not testing them here).
from relative_words_random_forest import get_relative_hand_features

# We create a class which represents a dummy point with x and y values/fields that we can 
# use to test the below functions wherever we need a dummy point
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

# We create a class which represents a dummy hand landmarks that we can 
# use to test the below functions wherever we need a dummy hand landmark
class HandLandmarks:
    def __init__(self, landmarks):
        self.landmark = landmarks

# With the below test, we are testing if the get_relative_hand_features function works correctly
# when we input valid landmarks. Specifically, we pass a list of three landmarks and check the output shape and size.
# We expect the function to return a non-empty numpy array of size corresponding to all distances.
def test_get_relative_hand_features_valid():
    try:
        input_landmarks = HandLandmarks([Point(0.1, 0.2), Point(0.3, 0.4), Point(0.5, 0.6)])
        output = get_relative_hand_features(input_landmarks)
        assert isinstance(output, np.ndarray), "Actual output is not a numpy array"
        assert output.size > 0, "We expected a non-empty array for valid landmarks"
        return "test_get_relative_hand_features_valid: PASSED \n"
    except AssertionError as e:
        return f"test_get_relative_hand_features_valid: FAILED \nReason: {str(e)} \n"

# With the below test, we are testing if the get_relative_hand_features function works correctly
# when the landmarks contain just two identical points. This is an edge case, and we expect the distances to be zero.
def test_get_relative_hand_features_identical_points():
    try:
        input_landmarks = HandLandmarks([Point(0.1, 0.2), Point(0.1, 0.2)])
        output = get_relative_hand_features(input_landmarks)
        assert np.allclose(output, [0.0, 0.0, 0.0]), "We expected all the distances to be zero for identical points"
        return "test_get_relative_hand_features_identical_points: PASSED \n"
    except AssertionError as e:
        return f"test_get_relative_hand_features_identical_points: FAILED \nReason: {str(e)} \n"
    
# With the below test, we are testing if the get_relative_hand_features function works correctly
# for a specific set of hand landmarks with known positions. We manually compute the expected distances 
# and distances from the center and compare them with the function output.
# Distance between (0,0) and (3,4): sqrt((3-0)^2 + (4-0)^2) = 5.0 (Pairwise distances)
# Distance between (0,0) and (6,8): sqrt((6-0)^2 + (8-0)^2) = 10.0 (Pairwise distances)
# Distance between (3,4) and (6,8): sqrt((6-3)^2 + (8-4)^2) = 5.0 (Pairwise distances)
# Center point of the hand: [(0+3+6)/3, (0+4+8)/3] = (3.0, 4.0)
# Distance from (3.0, 4.0) to (0,0): sqrt((3-0)^2 + (4-0)^2) = 5.0
# Distance from (3.0, 4.0) to (3,4): sqrt((3-3)^2 + (4-4)^2) = 0.0
# Distance from (3.0, 4.0) to (6,8): sqrt((6-3)^2 + (8-4)^2) = 5.0
def test_get_relative_hand_features_known_input():
    try:
        input_landmarks = HandLandmarks([Point(0.0, 0.0),  Point(3.0, 4.0),  Point(6.0, 8.0)  ])
        pairwise_distances = [5.0, 10.0, 5.0]
        center_distances = [5.0, 0.0, 5.0]
        expected_output = pairwise_distances + center_distances
        output = get_relative_hand_features(input_landmarks)
        assert isinstance(output, np.ndarray), "Actual output is not a numpy array"
        assert np.allclose(output, expected_output), (f"The expected output was {expected_output}, but we got {output.tolist()}")
        return "test_get_relative_hand_features_known_input: PASSED \n"
    except AssertionError as e:
        return f"test_get_relative_hand_features_known_input: FAILED \nReason: {str(e)} \n"

# We run all tests and save results the to "relative_words_random_forest_test_results.txt" for future reference.
if __name__ == "__main__":
    result_file = "relative_words_random_forest_test_results.txt"
    results = []
    results.append(test_get_relative_hand_features_valid())
    results.append(test_get_relative_hand_features_identical_points())
    results.append(test_get_relative_hand_features_known_input())

    with open(result_file, "w") as f:
        f.writelines(results)
    print(f"We saved test results to {result_file}")