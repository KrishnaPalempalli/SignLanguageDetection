import mediapipe as mp
import numpy as np
import cv2
import pickle

# With this, we basically load the saved Random Forest model that we trained along with the LabelEncoder that was also saved
# so that we can use these during the live detection system below.
with open('./Random_Forest_Model.pkl', 'rb') as f:
    model_info = pickle.load(f)
model = model_info['model']
label_encoder = model_info['label_encoding']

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

# With this, we are initializing the webcam on the running device to start the live detection system.
cap = cv2.VideoCapture(0)

# With this, we initialize the MediaPipe Hands and Drawing modules, developed by Google, that we will use to get the coordinates of the key points 
# of a hand (fingertips, knuckles, etc. for example), along with that to be able to draw the bounding boxes on the camera screen as well.
# We also create an instance of the Hands class by saying this is not a static image as we are using a camera in live, 
# the max number of hands will be 1 as the signs we trained and tested involve only one hand, and setting a min detection confidence to be 
# 0.5 to be reasonably confident in detecting the hands, similar to what we did for feature extraction and training our model before.
mp_hands = mp.solutions.hands
mp_drawing_utils = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# With this, we do several things for the continuos live detection system until it is stopped, like displaying the detected land handmarks, 
# drawing bounding boxes, running the saved random forest model to get the prediction, and displaying the prediction on the screen.
while True:
    # We get a frame from the camera system, representing like a snapsot of the camera system feed at a point of time.
    # If the ret value is False, that means we failed to capture a frame, so we should break out of the loop and end the live detection system.
    # If the ret value if True, we should continue with the rest of the functionality.
    ret, frame = cap.read()
    if not ret:
        break

    # We get the height, width, and the number of channels (blue green and red color channels) from the frame
    height, width, num_channels = frame.shape
    # We need to convert the frame from GBR (default color format of OpenCV) to RGB, so that it is compatible with MediaPipe.
    new_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # We basically process the frame to do several things below:
    # We detect the key hand landmarks using the MediaPipe module
    results = hands.process(new_frame)
    results_multi_hand_landmarks = results.multi_hand_landmarks
    if results_multi_hand_landmarks:
        for hand_landmarks in results_multi_hand_landmarks:
            # We draw and connect the hand landmarks using the draw_landmarks function from the same module and pass in the frame, 
            # detected landmarks, and default values for drawing.
            mp_drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_drawing_styles.get_default_hand_landmarks_style(), mp_drawing_styles.get_default_hand_connections_style())
            # We get the relative features corresponding to the hand landmarks using the above function.
            data_points = get_relative_hand_features(hand_landmarks.landmark)
            # We run the saved model on the detected hand landmarks and relative features for the sign on the screen ahd get the predicted label.
            prediction = model.predict([data_points])
            predicted_label = label_encoder.inverse_transform(prediction)[0]

            # We create a bounding box based on the min and max detected hand landmarks/coordinates, rescale it based on the frame size, 
            # and display the bounding box along with the predicted label for the hand sign on the screen 
            x_position = [landmark.x for landmark in hand_landmarks.landmark]
            y_position = [landmark.y for landmark in hand_landmarks.landmark]
            x1 = int(min(x_position) * width) - 10
            y1 = int(min(y_position) * height) - 10
            x2 = int(max(x_position) * width) + 10
            y2 = int(max(y_position) * height) + 10
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
            cv2.putText(frame, predicted_label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        # When there is no hand, we display nothing on the screen with a bounding box around the entire frame
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 0), 2)
        cv2.putText(frame, "nothing", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)

    # We display all of the results on the frame on the screen
    cv2.imshow('Hand Sign Detection', frame)
    # We exit out of this loop if we press 'q' - a way for us to end the live detection system
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# With this, we are basically releasing and freeing the camera system and destroying all windows to stop the live detection system
cap.release()
cv2.destroyAllWindows()
