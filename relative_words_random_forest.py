import os
import cv2
import pickle
import time
import math
import numpy as np
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed
from sklearn.utils import shuffle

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
    hand_coordinates = [(point.x, point.y) for point in points.landmark]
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

# With this, we process a video at the video_path by opening it and loading/reading it, skipping videos we couldn't open,
# then processing and reading the video frame-by-frame, while ret is True and break otherwise as there are no frames left,
# by setting static_image-Mode = False as this is a video, converting to compatible RGB format, getting hand landmarks/positions/coordinates and
# the relative features using the MediaPipe Hands model and our previous function, and then returning the average of the identified features over all frames
# (so taking an average of each corresponding landmark across all the frames) and class label. If nothing was identified, then we return None.
def process_video(video_path, class_label):
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        print(f"We couldn't open the video at {video_path}")
        return None
    features_list = []
    with hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hand_model:
        while True:
            ret, frame = video.read()
            if not ret:
                break
            new_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hand_model.process(new_frame)
            results_multi_hand_landmarks = results.multi_hand_landmarks
            if results_multi_hand_landmarks:
                for hand_landmarks in results_multi_hand_landmarks:
                    relative_features = get_relative_hand_features(hand_landmarks)
                    features_list.append(relative_features)
    video.release()
    if features_list:
        return class_label, np.mean(features_list, axis=0)
    return None

# With this, we load and process video files in the dataset. We extract features for each video and create labeled feature sets.
# The dataset is organized into classes (one for each word), and the class name is used as the class label.
# We limit the number of classes to process using the max_num_classes value, which has 100 as the default. 
# For each video in the dataset, we call the process_video function from above to extract the features and labels.
# If the process_video function doesn't extract features (returns None), we just add the class label to the label array (y_data) 
# without corresponding features. Otherwise, the extracted features and label are added to the respective arrays.
# The features x_data and labels y_data are returned as numpy arrays, and the function prints the total number of processed videos 
# and the elapsed time. The extracted feature and label arrays will be used for training and testing the Random Forest model for words.
# We use parallelization for the video processing here.
def extract_features_from_videos(dataset_path, max_num_classes=100, n_jobs=-1):
    x_data = []
    y_data = []
    start_time = time.time()
    classes = sorted([class_dir for class_dir in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, class_dir))])[:max_num_classes]
    results = Parallel(n_jobs=n_jobs)(delayed(process_video)(os.path.join(dataset_path, class_label, video), class_label) for class_label in classes for video in os.listdir(os.path.join(dataset_path, class_label)) if video.endswith(('.mp4', '.avi', '.mov')))
    for result in results:
        if result:
            returned_label, returned_features = result
            y_data.append(returned_label)
            x_data.append(returned_features)
    elapsed_time = time.time() - start_time
    print(f"Processed {len(x_data)} videos in {elapsed_time // 60:.0f} minutes and {elapsed_time % 60:.0f} seconds.")
    x_data_array = np.array(x_data)
    y_data_array = np.array(y_data)
    return x_data_array, y_data_array

# We are saving the model that is trained to use the model later when we are doing the live detection system.
def save_model(model, file_name):
    with open(file_name, 'wb') as f:
        pickle.dump(model, f)

# With this, we are encoding the different labels/classes that we have like A, B, C, etc. for the training and testing data (y_data) into integers.
def encoding(y_data):
    label_encoding = LabelEncoder()
    y_data_encoded = label_encoding.fit_transform(y_data)
    return y_data_encoded, label_encoding

# With this, we split the dataset into training and testing sets for each class, ensuring that each class contributes 
# a proportion of data (80-20 by default) to the train and test sets respectively based on the test_ratio. The function handles edge cases by ensuring 
# at least one video per word is included in the test set is the 20% doesn't give us 1 video directly. 
# Data is grouped by class, shuffled for randomness, and then split into train and test sets.
def split_per_class(x_data, y_data, test_ratio=0.2, random_seed=42):
    np.random.seed(random_seed)
    x_train = []
    x_test = []
    y_train = []
    y_test = []
    class_data = {}
    for x, y in zip(x_data, y_data):
        if y not in class_data:
            class_data[y] = []
        class_data[y].append(x)

    for word_class, samples in class_data.items():
        samples = shuffle(samples, random_state=random_seed)
        num_samples = len(samples)
        num_test = max(1, math.ceil(test_ratio * num_samples))
        test_samples = samples[:num_test]
        train_samples = samples[num_test:]
        x_train.extend(train_samples)
        y_train.extend([word_class] * len(train_samples))
        x_test.extend(test_samples)
        y_test.extend([word_class] * len(test_samples))

    x_train_array = np.array(x_train)
    x_test_array = np.array(x_test)
    y_train_array = np.array(y_train)
    y_test_array = np.array(y_test)
    return x_train_array, x_test_array, y_train_array, y_test_array

# With this, we are basically training and testing a Random Forest model for the words. So the first thing we do
# is basically get the training and testing sets x_train, y_train, x_test, y_test. After this, we actaully use the RandomForestClassifier model from 
# sklearn library and pass in the following parameters: we want 200 trees in our Random Forest model each with
# a maximum depth of 30 levels, so we have n_estimators=200 and max_depth=30. We train this model with the training data
# and then save the model as Words_Random_Forest_Model.pkl to use later if needed. Then we test the Random Forest model on the test set
# and calculate the accuracy and classification report.
def train_and_test_random_forest(x_train, y_train, x_test, y_test, label_encoding):
    random_forest_model = RandomForestClassifier(n_estimators=200, max_depth=30, random_state=42)
    random_forest_model.fit(x_train, y_train)
    predictions = random_forest_model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Random Forest Test Accuracy: {accuracy * 100:.2f}%")
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    save_model({'model': random_forest_model, 'label_encoding': label_encoding}, 'Words_Random_Forest_Model.pkl')

# With this, we actually display the mapping between the class indices and the class names.
def display_label_mapping(label_encoding):
    class_mapping = {index: label for index, label in enumerate(label_encoding.classes_)}
    print("\nLabel Mapping (Index to Word):")
    for index, label in class_mapping.items():
        print(f"{index}: {label}")
    return class_mapping

# We have the path to the words dataset locally set in the Google Colab environment.
# We actually call the above functions to train and test the Random Forest Model and before 
# that we split the dataset into 80 train and 20 test split using our split function from above.
if __name__ == "__main__":
    dataset_path = "/content/sign-language-dataset-wlasl-videos/dataset/SL"
    x_data, y_data = extract_features_from_videos(dataset_path, max_num_classes=100)
    x_train, x_test, y_train, y_test = split_per_class(x_data, y_data, test_ratio=0.2)
    y_train_encoded, label_encoding = encoding(y_train)
    y_test_encoded = label_encoding.transform(y_test)
    label_mapping = display_label_mapping(label_encoding)
    train_and_test_random_forest(x_train, y_train_encoded, x_test, y_test_encoded, label_encoding)