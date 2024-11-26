import numpy as np
from PIL import Image
from torchvision import transforms
from joblib import Parallel, delayed
from math import floor
import os
import cv2
import pickle
import random
import torch
import logging

# We set up the following information to basically do logging of information, errors, time, etc.
# to keep track of everything we do in this preprocessing.
log_file = './processed_data_optical_flow/preprocessing_log.txt'
os.makedirs(os.path.dirname(log_file), exist_ok=True)
logging.basicConfig(filename=log_file, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',)
logging.info("Starting preprocessing pipeline...")

# We set some values and parameters that we will be using in the functions below
# We set a frame size of (128, 128) to not make the frame too small.
# We setup directories to load data from, store the processed data, and log information.
dataset_path = '/Users/krishnapalempalli/Downloads/SL'
output_path = './processed_data_optical_flow'
os.makedirs(output_path, exist_ok=True)
frame_size = (128, 128)  
random.seed(0) 

# We need to do transformations by converting to tensors and normalizing to be able to make it compatible with the CNN model that we will use below
transform_pipeline = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,)),])

# We compute the dense optical flow for the middle third of the frames in a video, 
# returning a list of flow images. We get a path for the video and the frame size from above.
# We go through the video and compute the dense optical flow (the motion of every pixel in a frame compared to a previous frame).
def compute_optical_flow(path, frame_size):
    cap = cv2.VideoCapture(path)
    total_num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # If we have less than 3 frames, then we can't get the middle third of frames, so we skip computation here.
    if total_num_frames < 3:
        logging.warning(f"Skipping {path}: Not enough frames.")
        cap.release()
        return []
    # We need to determine the actual start and end of the middle third of the video in terms of frames
    start_frame = total_num_frames // 3
    end_frame = 2 * (total_num_frames // 3)
    # We start at the start frame of the middle third
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, prev_frame = cap.read()
    if not ret:
        logging.error(f"Failed to read the starting frame of {path}")
        cap.release()
        return []
    # We do some processing for the frame by resizing and changing the color
    prev_frame = cv2.resize(prev_frame, frame_size)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    flows = [] 
    frame_count = start_frame

    # We go until we hit the end frame of the middle third
    while cap.isOpened() and frame_count < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        # We do some processing for the frame by resizing and changing the color
        frame = cv2.resize(frame, frame_size)
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # We actually compute the dense optical flow between two consecutive grayscale frames to measure motion. 
        # We convert the flow vectors into polar coordinates (magnitude and angle), normalize them for visualization, 
        # and stack them as a two-channel image.
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        angle = (angle * 180 / np.pi / 2).astype(np.uint8)
        flow_img = np.stack((magnitude, angle), axis=-1)
        flows.append(flow_img)
        prev_gray = curr_gray
        frame_count = frame_count + 1
    cap.release()
    logging.info(f"Computed optical flow for {len(flows)} frames in video: {path}")
    return flows

# We process a single video specified by a path and class name by computing the optical 
# flow for its frames and transforming this flow data into tensors for our CNN model.
def process_video(path, class_name):
    flows = compute_optical_flow(path, frame_size)
    if not flows:
        logging.warning(f"Failed to process video: {path}")
        return None
    processed_flows = [transform_pipeline(Image.fromarray(flow)) for flow in flows]
    stacked_flows = torch.stack(processed_flows)
    return (stacked_flows, class_name)

# We process all videos in a given class folder, splitting them into training (80%) and 
# testing (20%) sets, and computes optical flow for each video. We only limit to 7 videos per class to 
# avoid huge imbalances between the data, with error handling incorporated.
def process_class_videos(class_folder, class_name):
    videos = [os.path.join(class_folder, vid) for vid in os.listdir(class_folder) if vid.endswith(('.mp4', '.avi', '.mov'))]
    if not videos:
        logging.warning(f"No videos found in class '{class_name}'. Skipping...")
        return []
    videos = random.sample(videos, min(len(videos), 7))
    # We perform 80-20 train-test split, while ensuring that at least 1 video is in training
    num_videos = len(videos)
    split_index = max(1, floor(num_videos * 0.8)) 
    train_videos = videos[:split_index]
    test_videos = videos[split_index:]
    results = []
    processed_count = 0

    # We process the training set videos using the previous function here
    for video_path in train_videos:
        result = process_video(video_path, class_name)
        if result:
            results.append(("train", result))
            processed_count += 1
            logging.info(f"Processed video {processed_count}/{len(videos)} in class '{class_name}' (train)")
    # We process the testing set videos using the previous function here
    for video_path in test_videos:
        result = process_video(video_path, class_name)
        if result:
            results.append(("test", result))
            processed_count += 1
            logging.info(f"Processed video {processed_count}/{len(videos)} in class '{class_name}' (test)")
    logging.info(f"Finished processing class '{class_name}'. Total videos processed: {processed_count}/{len(videos)}")
    return results

# Below, is our main call where we basically parallelize the processing loop with all the functions from above.
# We identify all class folders in the dataset. We processes each class in parallel using joblib.Parallel.
# We split the results into training and testing datasets. We shuffle and save the processed data as .pkl files for later use.
# We log all of the information as well to keep track of everything.
if __name__ == "__main__":
    class_folders = [os.path.join(dataset_path, class_name) for class_name in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, class_name))]
    class_names = [os.path.basename(folder) for folder in class_folders]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    logging.info("Starting video processing...")
    results = Parallel(n_jobs=-1)(delayed(process_class_videos)(folder, name) for folder, name in zip(class_folders, class_names))
    train_data = []
    test_data = []
    for class_results in results:
        for split, data in class_results:
            if split == "train":
                train_data.append(data)
            elif split == "test":
                test_data.append(data)
    random.shuffle(train_data)
    random.shuffle(test_data)
    with open(os.path.join(output_path, "train_data.pkl"), "wb") as f:
        pickle.dump(train_data, f)
    with open(os.path.join(output_path, "test_data.pkl"), "wb") as f:
        pickle.dump(test_data, f)
    with open(os.path.join(output_path, "class_to_idx.pkl"), "wb") as f:
        pickle.dump(class_to_idx, f)
    logging.info("Optical flow data preprocessing complete. All data saved successfully.")

