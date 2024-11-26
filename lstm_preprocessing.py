import numpy as np
from PIL import Image
from torchvision import transforms, models
from joblib import Parallel, delayed
from torch import nn
from datetime import datetime
import os
import cv2
import torch
import pickle

# We set some values and parameters that we will be using in the functions below
# We set the number of frames to be 30, so that we can uniformly sample 30 frames from the video.
# We set a frame size of (224, 224) to not make the frame too small.
# We setup directories to store the processed data and log information.
num_frames = 30 
frame_size = (224, 224)
output_directory = './preprocessed_data_lstm'
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
log_file = os.path.join(output_directory, "lstm_preprocessing_log.txt")

# We transform the frame by resizing and normalizing to be able to make it compatible with the CNN model that we will use below
frame_transform = transforms.Compose([transforms.Resize(frame_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),])

# We are using a PyTorch module to extract features from images using a pretrained CNN (ResNet)
# excluding the fully connected layer. The input would be a PyTorch tensor of an image batch and the output
# would be the extracted features with reduced dimensions
class CNNFeatureExtractor(nn.Module):
    def __init__(self, pretrained_model):
        super(CNNFeatureExtractor, self).__init__()
        self.feature_extractor = nn.Sequential(*list(pretrained_model.children())[:-1])
    def forward(self, x):
        x = self.feature_extractor(x)
        return x.view(x.size(0), -1)

# We basically using the pretrained CNN model (ResNet) for the our purposes here and set up the model
pretrained_resnet = models.resnet18(pretrained=True)
cnn_feature_extractor = CNNFeatureExtractor(pretrained_resnet).to(device)
cnn_feature_extractor.eval()

# We get 30 (num_frames) frames spaced uniformly across the video at the specified path 
# and apply several preprocessing transformations we mentioned above along with chnaging to RGB format. 
# So we output a PyTorch tensor with the transformed frames and if the video has fewer frames than required, we pad with black frames.
def extract_frames_uniformly(path, num_frames, transformation):
    cap = cv2.VideoCapture(path)
    total_num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # We will return none if the total number of frames is less than 1 frame.
    if total_num_frames <= 0:
        cap.release()
        return None
    indices = np.linspace(0, total_num_frames - 1, num_frames, dtype=int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(frame)
        frames.append(transformation(frame))
    cap.release()
    # We will pad with black frames if the number of frames extracted is less than 30 frames to keep it consistent.
    while len(frames) < num_frames:
        frames.append(torch.zeros(3, *frame_size))
    return torch.stack(frames)

# We extract high-level features from the input batch of frames using the CNN feature extractor from above.
# We output a PyTorch tensor with extracted features for each frame.
def extract_cnn_features(frames):
    with torch.no_grad():
        frames = frames.to(device)
        features = cnn_feature_extractor(frames)
    return features.cpu()

# We process a single video file by extracting the frames, applying the CNN model to extract features, 
# and saving the results as a pickle file, with error handling incorporated as well.
def process_video(path, folder_name, output_directory):
    try:
        frames = extract_frames_uniformly(path, num_frames, frame_transform)
        if frames is None:
            return None
        features = extract_cnn_features(frames) 
        video_name = os.path.splitext(os.path.basename(path))[0]
        output_path = os.path.join(output_directory, f"{video_name}.pkl")
        with open(output_path, "wb") as f:
            pickle.dump((features, folder_name), f)
        return output_path
    except Exception as e:
        log_message(f"There was an error processing video {path}: {e}")
        return None

# We use the following function to add messages to our text file to keep track of thing
def log_message(message):
    with open(log_file, "a") as log:
        log.write(f"{datetime.now()} - {message}\n")
    print(message)

# We process an entire dataset by going through the class folders, extracting the features from all videos, 
# and saving them in the specified output directory using the functions mentioned above.
def preprocess_dataset(dataset_path, num_classes, output_directory):
    os.makedirs(output_directory, exist_ok=True)
    log_message("Starting preprocessing...")
    subfolders = [folder for folder in sorted(os.listdir(dataset_path)) if os.path.isdir(os.path.join(dataset_path, folder)) and os.listdir(os.path.join(dataset_path, folder))]
    subfolders = subfolders[:num_classes]
    # We create and save a class to index mapping to keep track of things
    class_to_idx = {class_name: idx for idx, class_name in enumerate(subfolders)}
    with open(os.path.join(output_directory, 'class_to_idx.pkl'), 'wb') as f:
        pickle.dump(class_to_idx, f)
    # We process each class subfolder one by one below
    total_videos = 0
    for folder_name in subfolders:
        folder_path = os.path.join(dataset_path, folder_name)
        if os.path.isdir(folder_path):
            log_message(f"Processing class: {folder_name}")
            processed_files = process_class_videos(folder_path, folder_name, output_directory)
            total_videos = total_videos + len(processed_files)
            log_message(f"Processed {len(processed_files)} videos in class {folder_name}.")
    log_message(f"Preprocessing complete. Total processed videos: {total_videos}. Files saved to {output_directory}.")

# We process all the videos in a class subfolder, extracting features for each video, and saveing them
# using the functions mentioned above and we do this in parallel to reduce the runtime of our code.
def process_class_videos(class_folder, folder_name, output_directory):
    video_files = [os.path.join(class_folder, v) for v in os.listdir(class_folder) if v.endswith(('.mp4', '.avi', '.mov'))]
    if not video_files:
        log_message(f"Skipping empty folder: {class_folder}")
        return []
    results = Parallel(n_jobs=-1)(delayed(process_video)(video_path, folder_name, output_directory) for video_path in video_files)
    return [result for result in results if result is not None]

# This is our path to our dataste and we specify to run for the first 100 classes to just ensure our implementation is working
# and to observe the results and see how the model is performing. So we run the preprocessing logic below.
if __name__ == "__main__":
    dataset_path = '/Users/krishnapalempalli/Downloads/SL'  
    num_classes = 100
    preprocess_dataset(dataset_path, num_classes, output_directory)