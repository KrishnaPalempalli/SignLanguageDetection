import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
import time
from sklearn.model_selection import train_test_split
import contextlib
from joblib import Parallel, delayed
import random

# With this, we initialize the MediaPipe Hands module, developed by Google, that we will use to get the coordinates of the key points 
# of a hand (fingertips, knuckles, etc. for example).
hands = mp.solutions.hands

# With this, we calculate the relative hand features for the hand_landmarks (points) extracted using MediaPipe Hands model.
# So, we extract the x and y coordinates of the hand landmarks. Then, we calculate two features. The first one is
# pairwise distances/Euclidean distance between all the distinctive landmarks/coordinates, capturing the relative distances between 
# keypoints like fingertips, knuckles, etc. using the np.linalg.norm. The second is distances (Euclidean again using 
# np.linalg.norm) from the center point of the hand and the landmarks/coordinates, approximated as the average point of all the landmarks. These 
# features are concatenated into one feature vector to be used for our Random Forest Model training and testing.
def get_relative_hand_features(points):
    hand_coordinates = [(point.x, point.y) for point in points]
    hand_coordinates_array = np.array(hand_coordinates)
    hand_center_point = np.mean(hand_coordinates_array, axis=0)
    pairwise_landmarks_distances = []
    for i in range(len(hand_coordinates_array)):
        for j in range(i + 1, len(hand_coordinates_array)):
            pairwise_distance = np.linalg.norm(hand_coordinates_array[i] - hand_coordinates_array[j])
            pairwise_landmarks_distances.append(pairwise_distance)
    distances_to_center = [np.linalg.norm(coordinate - hand_center_point) for coordinate in hand_coordinates_array]
    features = np.concatenate([pairwise_landmarks_distances, distances_to_center])
    return features

# With this, we load/process all the images from the dataset and create an 80-20 train-test split to create the training and testing sets by each class.
# We get the hand landmark/poisitions/coordinates features, remove any None values returned by either imread or MediaHandPipe due to not loading the image
# or recognizing any hand landmarks, and store the rest of them in train and test pickle files for later use. All of this is done in parallel.
# We also save how long this process takes and how many images we have processed in a text file.
def split_data(dataset_path, n_jobs=-1, random_seed=42):
    x_train = []
    y_train = []
    x_test = []
    y_test = []
    start_time = time.time()
    number_images_processed = 0
    asl_classes = [class_dir for class_dir in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, class_dir))]
    if not asl_classes:
        raise ValueError("No valid classes were found in the dataset path.")
    random.seed(random_seed)

    for asl_class_label in asl_classes:
        class_directory = os.path.join(dataset_path, asl_class_label)
        image_files = [image_file for image_file in os.listdir(class_directory) if image_file.endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            print(f"Warning: No images were found for class '{asl_class_label}'")
            continue
        random.shuffle(image_files)
        total_number_images = len(image_files)
        train_size = int(total_number_images * 0.8)
        train_images = image_files[:train_size]
        test_images = image_files[train_size:]
        train_set_path = [os.path.join(class_directory, image) for image in train_images]
        test_set_path = [os.path.join(class_directory, image) for image in test_images]

        train_set = Parallel(n_jobs=n_jobs)(delayed(process_image_with_env)(image_path, asl_class_label) for image_path in train_set_path)
        train_set = [extraction for extraction in train_set if extraction is not None]
        x_train.extend([feature for label, feature in train_set])
        y_train.extend([label for label, feature in train_set])
        test_set = Parallel(n_jobs=n_jobs)(delayed(process_image_with_env)(image_path, asl_class_label) for image_path in test_set_path)
        test_set = [extraction for extraction in test_set if extraction is not None]
        x_test.extend([feature for label, feature in test_set])
        y_test.extend([label for label, feature in test_set])
        number_images_processed = number_images_processed + len(train_set) + len(test_set)

    save_data(x_train, 'train_data_x.pkl')
    save_data(y_train, 'train_data_y.pkl')
    save_data(x_test, 'test_data_x.pkl')
    save_data(y_test, 'test_data_y.pkl')
    with open("Hand_Detection_Processing_Information.txt", "a") as f:
        with contextlib.redirect_stdout(f):
            elapsed_time = time.time() - start_time
            print(f"Processed {number_images_processed} images in total")
            print(f"Time for Processing: {int(elapsed_time // 60)} minutes, {int(elapsed_time % 60)} seconds")

# With this, we process an image by reading it, converting to compatible RGB format, getting hand landmarks/positions/coordinates using the 
# MediaPipe Hands model and our previous function, and then getting the relative features using our above function,
# and then returning the identified features and class label.
def process_image(image_path, class_label):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Image at {image_path} could not be read.")
        return None
    new_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3) as hand_model:
        results = hand_model.process(new_image)
        results_multi_hand_landmarks = results.multi_hand_landmarks
        if results_multi_hand_landmarks:
            for hand_landmarks in results_multi_hand_landmarks:
                features = get_relative_hand_features(hand_landmarks.landmark)
                return class_label, features
    return None

# With this, we are trying to explicitly set the environment variable for each worker process, where we want to disable the GPU to ensure no errors occur
def process_image_with_env(image_path, class_label):
    os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
    return process_image(image_path, class_label)

# With this, we save the processed data, features and labels, into pickle files for later use.
def save_data(data, name):
    with open(name, 'wb') as f:
        pickle.dump(data, f)

# This is the local path to our dataset
# We do the whole processing in parallel with this.
if __name__ == "__main__":
    dataset_path = '/Users/krishnapalempalli/Downloads/asl_alphabet_train_copy'
    split_data(dataset_path, n_jobs=-1, random_seed=42)
