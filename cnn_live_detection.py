# import cv2
# import torch
# import numpy as np
# from torchvision import transforms, datasets
# from PIL import Image
# import mediapipe as mp
# import torch.nn as nn
# import torch.nn.functional as F

# # Define the ASLCNN model
# class ASLCNN(nn.Module):
#     def __init__(self):
#         super(ASLCNN, self).__init__()
#         self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.dropout = nn.Dropout(p=0.3)
#         self.fc1 = nn.Linear(64 * 32 * 32, 512)
#         self.fc2 = nn.Linear(512, len(dataset.classes))

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = x.view(-1, 64 * 32 * 32)
#         x = self.dropout(x)
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)
#         return x

# # Load the trained CNN model
# model_path = "./asl_cnn_model.pth"
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# # Define the preprocessing transformations for the CNN
# transform_pipeline = transforms.Compose(
#     [
#         transforms.Resize((128, 128)),
#         transforms.ToTensor(),
#         transforms.Normalize((0.5,), (0.5,)),
#     ]
# )

# data_path = '/Users/krishnapalempalli/Downloads/asl_alphabet_train'
# dataset = datasets.ImageFolder(data_path, transform=transform_pipeline)

# # Initialize the model and load weights
# model = ASLCNN()
# model.load_state_dict(torch.load(model_path))
# model.to(device)
# model.eval()  # Set the model to evaluation mode

# # Initialize MediaPipe Hands module
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# # Initialize the webcam
# cap = cv2.VideoCapture(0)

# while True:
#     # Capture frame-by-frame
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Convert the frame to RGB for MediaPipe processing
#     frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = hands.process(frame_rgb)

#     if results.multi_hand_landmarks:
#         for hand_landmarks in results.multi_hand_landmarks:
#             # Extract hand bounding box
#             x_ = [landmark.x for landmark in hand_landmarks.landmark]
#             y_ = [landmark.y for landmark in hand_landmarks.landmark]

#             # Expand the bounding box
#             x_min = min(x_)
#             y_min = min(y_)
#             x_max = max(x_)
#             y_max = max(y_)

#             # Adjust margins for zooming out
#             margin_x = (x_max - x_min) * 0.5  # 50% of the bounding box width
#             margin_y = (y_max - y_min) * 0.5  # 50% of the bounding box height

#             x1 = int((x_min - margin_x) * frame.shape[1])
#             y1 = int((y_min - margin_y) * frame.shape[0])
#             x2 = int((x_max + margin_x) * frame.shape[1])
#             y2 = int((y_max + margin_y) * frame.shape[0])

#             # Ensure bounding box is within image bounds
#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

#             # Crop the hand region
#             hand_crop = frame[y1:y2, x1:x2]
#             if hand_crop.size != 0:  # Ensure crop is valid
#                 # Convert to grayscale and apply histogram equalization
#                 hand_crop_gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
#                 hand_crop_enhanced = cv2.equalizeHist(hand_crop_gray)

#                 # Convert back to 3-channel image for CNN input
#                 hand_crop_enhanced_rgb = cv2.cvtColor(hand_crop_enhanced, cv2.COLOR_GRAY2RGB)

#                 # Preprocess the cropped and enhanced hand region
#                 hand_image = Image.fromarray(hand_crop_enhanced_rgb)
#                 input_tensor = transform_pipeline(hand_image).unsqueeze(0).to(device)

#                 # Display the input passed to the CNN
#                 preprocessed_image = input_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
#                 preprocessed_image = (preprocessed_image * 0.5 + 0.5) * 255  # Denormalize for visualization
#                 preprocessed_image = preprocessed_image.astype(np.uint8)

#                 cv2.imshow("Preprocessed Input to CNN", preprocessed_image)

#                 # Perform inference
#                 with torch.no_grad():
#                     outputs = model(input_tensor)
#                     predicted_class_index = outputs.argmax(dim=1).item()
#                     predicted_label = dataset.classes[predicted_class_index]

#                 # Draw bounding box and display prediction
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                 cv2.putText(
#                     frame,
#                     f"Prediction: {predicted_label}",
#                     (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     1,
#                     (0, 255, 0),
#                     2,
#                     cv2.LINE_AA,
#                 )

#     # Display the resulting frame
#     cv2.imshow("Hand Sign Detection", frame)

#     # Exit loop on pressing 'q'
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # Release the capture and destroy all windows
# cap.release()
# cv2.destroyAllWindows()

import cv2
import torch
import numpy as np
from torchvision import transforms, datasets
from PIL import Image
import mediapipe as mp
import torch.nn as nn
import torch.nn.functional as F


# We first define CNN model used for detecting and classifying ASL hand signs.
class ASLCNN(nn.Module):
    """
    This CNN model is trained to classify American Sign Language hand signs.
    It processes input images and predicts the corresponding hand sign label.
    """

    def __init__(self):
        super(ASLCNN, self).__init__()
        # these are the convolutional layers to extract features from the input image
        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=1
        )  # the first layer
        self.pool = nn.MaxPool2d(2, 2)  # we need the max pooling layer for downsampling
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(
            p=0.3
        )  # we have the drop out layer to prevent overfitting
        # we then have the full and final layer for classification
        self.fc1 = nn.Linear(64 * 32 * 32, 512)
        self.fc2 = nn.Linear(512, len(dataset.classes))

    def forward(self, x):
        """
        This function defines the forward pass for the CNN.
        Input is processed through the layers to produce a prediction.
        """
        x = self.pool(
            F.relu(self.conv1(x))
        )  # we first have the first convolution + pooling
        x = self.pool(F.relu(self.conv2(x)))
        # from this we then flatten the output for the fully connected layers, apply dropout, then use
        #  the first fully connected layer and final layer for predictions
        x = x.view(-1, 64 * 32 * 32)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# after we then load the saved model and dataset metadata for inference
model_path = "./asl_cnn_model.pth"  # this is the path to the trained model file
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# we then define the preprocessing pipeline used to format images for the model
# by resizing the images to 128x128 pixels, converting the image to a PyTorch tensor, and then normalizing pixel values to [-1, 1]
transform_pipeline = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)

# we load the ASL dataset to retrieve class labels
data_path = "/Users/krishnapalempalli/Downloads/asl_alphabet_train"
dataset = datasets.ImageFolder(data_path, transform=transform_pipeline)

# Initialize and prepare the CNN model for use by loading the pretrained weights,
# move the model to the appropriate device, and set the model to evaluation mode
model = ASLCNN()
model.load_state_dict(torch.load(model_path))
model.to(device)
model.eval()

# here we initialize the MediaPipe Hands module for detecting hand landmarks in video frames.
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,  # we process the real-time video frames
    max_num_hands=1,  # here we detect only one hand
    min_detection_confidence=0.5,  # this is the minimum confidence threshold
)

# here we start capturing live video from the webcam.
cap = cv2.VideoCapture(0)

# starting in this loop we continously process video frames until the system is stopped.
while True:
    # while true we capture a single frame from the webcam else exit the loop if the frame cannot be read
    ret, frame = cap.read()
    if not ret:
        break

    # we convert here the frame to RGB format for compatibility with MediaPipe.
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # we then use MediaPipe to process the frame and detect hand landmarks.
    results = hands.process(frame_rgb)
    if results.multi_hand_landmarks:  # first check if hands were detected
        for hand_landmarks in results.multi_hand_landmarks:
            # within the loop we find/check hand landmarks and calculate bounding box dimensions.
            x_ = [landmark.x for landmark in hand_landmarks.landmark]
            y_ = [landmark.y for landmark in hand_landmarks.landmark]
            x_min, x_max = min(x_), max(x_)
            y_min, y_max = min(y_), max(y_)
            margin_x = (
                x_max - x_min
            ) * 0.5  # we expand the bounding box here horizontally
            margin_y = (y_max - y_min) * 0.5

            # in this portion we then convert bounding box coordinates from normalized to pixel values.
            x1 = max(0, int((x_min - margin_x) * frame.shape[1]))
            y1 = max(0, int((y_min - margin_y) * frame.shape[0]))
            x2 = min(frame.shape[1], int((x_max + margin_x) * frame.shape[1]))
            y2 = min(frame.shape[0], int((y_max + margin_y) * frame.shape[0]))

            # here we crop out hand region from the frame.
            hand_crop = frame[y1:y2, x1:x2]
            if hand_crop.size != 0:  # we first make sure the crop is valid
                # if the crop is valid we preprocess the cropped image for input to the CNN,
                # convert to grayscale, enhance contrast, the covnvert to RGB to prepare tensor input
                hand_crop_gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
                hand_crop_enhanced = cv2.equalizeHist(hand_crop_gray)
                hand_crop_enhanced_rgb = cv2.cvtColor(
                    hand_crop_enhanced, cv2.COLOR_GRAY2RGB
                )
                hand_image = Image.fromarray(hand_crop_enhanced_rgb)
                input_tensor = transform_pipeline(hand_image).unsqueeze(0).to(device)

                # we then run the model to predict the hand sign.
                with torch.no_grad():
                    outputs = model(input_tensor)
                    predicted_class_index = outputs.argmax(
                        dim=1
                    ).item()  # Get class index and map index to label
                    predicted_label = dataset.classes[predicted_class_index]

                # we draw the bounding box and prediction text on the original frame.
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Prediction: {predicted_label}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
    # at this point we show the annotated frame in a window
    cv2.imshow("Hand Sign Detection", frame)
    # the user can then quit by pressing 'q'.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# at the end we release resources and close the video window.
cap.release()
cv2.destroyAllWindows()
