import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import cv2
from PIL import Image
from cnn_last_frame_extraction import ASLCNN, ASLVideoDataset, transform_pipeline

test_results = {}


# Test 1: Last Frame Extraction - Normal Case
def test_last_frame_extraction():
    """
    Test last-frame extraction for a normal video.
    Verifies that the function extracts the correct last frame.
    """
    print("Running test_last_frame_extraction...")
    dummy_video_path = "dummy_video.avi"
    frame_size = (128, 128)

    # Create a dummy video with 10 frames
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(dummy_video_path, fourcc, 10.0, frame_size)
    for i in range(10):
        frame = np.full((frame_size[0], frame_size[1], 3), i * 25, dtype=np.uint8)  # Gradually brightening frames
        out.write(frame)
    out.release()

    try:
        # Extract last frame using ASLVideoDataset's method
        dataset = ASLVideoDataset([(dummy_video_path, "dummy_label")], transform=None)
        extracted_frame = dataset._extract_last_frame(dummy_video_path)

        # Validate the last frame content
        extracted_np = np.array(extracted_frame)
        expected_np = np.full((frame_size[0], frame_size[1], 3), 225, dtype=np.uint8)
        assert np.array_equal(extracted_np, expected_np), "Last frame does not match expected"
        test_results["test_last_frame_extraction"] = "Passed"
        print("test_last_frame_extraction: Passed")
    except Exception as e:
        test_results["test_last_frame_extraction"] = f"Failed - {str(e)}"
        print(f"test_last_frame_extraction: Failed - {e}")

    os.remove(dummy_video_path)


# Test 2: Last Frame Extraction - Corrupted Video
def test_last_frame_extraction_corrupted_video():
    """
    Test last-frame extraction with a corrupted video file.
    Verifies that the function handles errors
    """
    print("Running test_last_frame_extraction_corrupted_video...")
    corrupted_video_path = "corrupted_video.avi"

    # Create a corrupted file
    with open(corrupted_video_path, "wb") as f:
        f.write(b"This is not a valid video file.")

    try:
        dataset = ASLVideoDataset([(corrupted_video_path, "dummy_label")], transform=None)
        dataset._extract_last_frame(corrupted_video_path)
        test_results["test_last_frame_extraction_corrupted_video"] = "Failed - No error raised for corrupted video"
        print("test_last_frame_extraction_corrupted_video: Failed - No error raised for corrupted video")
    except Exception as e:
        test_results["test_last_frame_extraction_corrupted_video"] = "Passed"
        print("test_last_frame_extraction_corrupted_video: Passed")

    os.remove(corrupted_video_path)


# Test 3: Dataset Initialization with No Videos
def test_dataset_no_videos():
    """
    Test dataset initialization when no videos are provided.
    Verifies that the dataset handles empty inputs
    """
    print("Running test_dataset_no_videos...")
    try:
        dataset = ASLVideoDataset([], transform=None)
        assert len(dataset) == 0, "Dataset length should be 0 for no videos"
        test_results["test_dataset_no_videos"] = "Passed"
        print("test_dataset_no_videos: Passed")
    except Exception as e:
        test_results["test_dataset_no_videos"] = f"Failed - {str(e)}"
        print(f"test_dataset_no_videos: Failed - {e}")


# Test 4: Model Initialization - Edge Cases
def test_model_initialization():
    """
    Test the initialization of the CNN model.
    """
    print("Running test_model_initialization...")
    try:
        model = ASLCNN()
        assert isinstance(model.conv1, nn.Conv2d), "conv1 should be a Conv2D layer"
        assert model.fc2.out_features > 0, "Output layer should have a positive number of classes"
        test_results["test_model_initialization"] = "Passed"
        print("test_model_initialization: Passed")
    except Exception as e:
        test_results["test_model_initialization"] = f"Failed - {str(e)}"
        print(f"test_model_initialization: Failed - {e}")


# Test 5: Forward Pass with Invalid Input
def test_model_forward_pass_invalid_input():
    """
    Test the forward pass of the CNN model with invalid input data.
    Verifies that the function handles incorrect input
    """
    print("Running test_model_forward_pass_invalid_input...")
    try:
        model = ASLCNN()
        invalid_input = torch.randn(1, 1, 128, 128)  # Invalid input: single channel instead of 3
        model(invalid_input)
        test_results["test_model_forward_pass_invalid_input"] = "Failed - No error raised for invalid input"
        print("test_model_forward_pass_invalid_input: Failed - No error raised for invalid input")
    except Exception as e:
        test_results["test_model_forward_pass_invalid_input"] = "Passed"
        print("test_model_forward_pass_invalid_input: Passed")


# Test 6: Overfitting - Large Dataset (Fail Gracefully)
def test_model_overfitting_large_dataset():
    """
    Test the model's ability to handle a large synthetic dataset gracefully during overfitting.
    """
    print("Running test_model_overfitting_large_dataset...")
    try:
        # Created a large synthetic dataset
        num_classes = 1000
        synthetic_data = [
            (torch.randn(3, 128, 128), i % num_classes) for i in range(10000)
        ]
        train_loader = DataLoader(synthetic_data, batch_size=32, shuffle=True)

        model = ASLCNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        # Train for a single epoch
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        test_results["test_model_overfitting_large_dataset"] = "Passed"
        print("test_model_overfitting_large_dataset: Passed")
    except Exception as e:
        test_results["test_model_overfitting_large_dataset"] = f"Failed - {str(e)}"
        print(f"test_model_overfitting_large_dataset: Failed - {e}")


# Run all tests
def run_tests():
    """
    Run all defined tests and display the results.
    """
    test_last_frame_extraction()
    test_last_frame_extraction_corrupted_video()
    test_dataset_no_videos()
    test_model_initialization()
    test_model_forward_pass_invalid_input()
    test_model_overfitting_large_dataset()

    print("\nTest Results:")
    for test_name, result in test_results.items():
        print(f"{test_name}: {result}")


if __name__ == "__main__":
    run_tests()