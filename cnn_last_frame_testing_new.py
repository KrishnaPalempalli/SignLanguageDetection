import os
import unittest
import shutil
import torch
from torchvision import transforms
from cnn_last_frame_extraction import ASLVideoDataset, ASLCNN, ASLModelTrainer
from PIL import Image
import cv2
import numpy as np

# Directory for testing
TEST_VIDEO_DIR = "test_videos"

# Transformation pipeline for dataset
transform_pipeline = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

# Function to create a dummy video with customizable frames
def create_dummy_video(filepath, num_frames=10, resolution=(128, 128)):
    width, height = resolution
    fps = 1
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filepath, fourcc, fps, (width, height))

    # Write frames with random colors to the video
    for i in range(num_frames):
        frame_color = tuple(np.random.randint(0, 256, size=3).tolist())  # Random BGR color
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = frame_color
        out.write(frame)

    # Release the VideoWriter object
    out.release()
    print(f"Dummy video saved as {filepath}")

class TestASLVideoDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.makedirs(TEST_VIDEO_DIR, exist_ok=True)

        create_dummy_video(os.path.join(TEST_VIDEO_DIR, "video1.mp4"), num_frames=10)
        create_dummy_video(os.path.join(TEST_VIDEO_DIR, "video2.mp4"), num_frames=1)
        create_dummy_video(os.path.join(TEST_VIDEO_DIR, "video3.mp4"), num_frames=0)  # Edge case

    @classmethod
    # Clean up test directory after tests
    def tearDownClass(cls):
        shutil.rmtree(TEST_VIDEO_DIR)

    # Ensure dataset length matches the number of videos
    def test_dataset_length(self):
        video_list = [(os.path.join(TEST_VIDEO_DIR, f"video{i}.mp4"), "class1") for i in range(1, 4)]
        dataset = ASLVideoDataset(video_list, transform=transform_pipeline)
        self.assertEqual(len(dataset), 3)

    # Ensure the dataset returns the correct last frame and label
    def test_last_frame_extraction(self):
        video_list = [(os.path.join(TEST_VIDEO_DIR, "video1.mp4"), "class1")]
        dataset = ASLVideoDataset(video_list, transform=transform_pipeline)
        last_frame, label = dataset[0]
        self.assertEqual(last_frame.shape, (3, 64, 64))  # Check transformation applied
        self.assertEqual(label, 0)  # Check label mapping

    # Empty video should be handled correctly
    def test_empty_video(self):
        video_list = [(os.path.join(TEST_VIDEO_DIR, "video3.mp4"), "class1")]
        dataset = ASLVideoDataset(video_list, transform=transform_pipeline)
        with self.assertRaises(ValueError):
            dataset[0]

    # Test for a single frame video
    def test_single_frame_video(self):
        video_list = [(os.path.join(TEST_VIDEO_DIR, "video2.mp4"), "class1")]
        dataset = ASLVideoDataset(video_list, transform=transform_pipeline)
        last_frame, label = dataset[0]
        self.assertEqual(last_frame.shape, (3, 64, 64))  # Check transformation applied
        self.assertEqual(label, 0)  # Check label mapping

    # Ensures transformation pipeline is applied correctly
    def test_transformation_pipeline(self):
        video_list = [(os.path.join(TEST_VIDEO_DIR, "video1.mp4"), "class1")]
        dataset = ASLVideoDataset(video_list, transform=transform_pipeline)
        last_frame, _ = dataset[0]
        pil_image = transforms.ToPILImage()(last_frame)
        self.assertEqual(pil_image.size, (64, 64))  # Check resized dimensions

class TestASLCNN(unittest.TestCase):
    def setUp(self):
        self.num_classes = 5
        self.model = ASLCNN(self.num_classes)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.input_tensor = torch.randn(4, 3, 64, 64).to(self.device)  # Batch size 4, 3 channels, 64x64

    def test_model_initialization(self):
        self.assertIsInstance(self.model, ASLCNN, "Model is not an instance of ASLCNN")

    def test_forward_pass(self):
        self.model.to(self.device)
        output = self.model(self.input_tensor)
        self.assertEqual(output.shape, (4, self.num_classes), "Output shape is incorrect")

    # Tests error handling for invalid input dimensions
    def test_invalid_input(self):
        invalid_tensor = torch.randn(4, 1, 64, 64).to(self.device)  # Incorrect number of channels
        self.model.to(self.device)
        with self.assertRaises(RuntimeError, msg="Model did not raise an error for invalid input"):
            self.model(invalid_tensor)

    # Ensures the model has trainable parameters
    def test_parameter_count(self):
        param_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertGreater(param_count, 0, "Model should have trainable parameters")

class TestASLModelTrainer(unittest.TestCase):
    def setUp(self):
        self.num_classes = 5
        self.model = ASLCNN(self.num_classes)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # Dummy data for loaders
        self.input_tensor = torch.randn(10, 3, 64, 64)  # 10 samples, 3 channels, 64x64
        self.labels = torch.randint(0, self.num_classes, (10,))  # Random labels for 10 samples
        self.dataset = list(zip(self.input_tensor, self.labels))
        self.train_loader = torch.utils.data.DataLoader(self.dataset, batch_size=2, shuffle=True)
        self.val_loader = torch.utils.data.DataLoader(self.dataset, batch_size=2, shuffle=False)
        self.test_loader = torch.utils.data.DataLoader(self.dataset, batch_size=2, shuffle=False)

        self.trainer = ASLModelTrainer(self.model, self.train_loader, self.val_loader, self.test_loader, self.device)

    def test_trainer_initialization(self):
        self.assertIsInstance(self.trainer, ASLModelTrainer, "Trainer is not an instance of ASLModelTrainer")

    # Tests if training loop runs one epoch
    def test_training_step(self):
        self.trainer.train(epochs=1)
        # Ensure the model is in training mode
        self.assertTrue(self.model.training, "Model is not in training mode after training")

    # Tests validation step
    def test_validation_step(self):
        val_loss, val_accuracy = self.trainer.evaluate(self.val_loader)
        self.assertIsInstance(val_loss, float, "Validation loss should be a float")
        self.assertIsInstance(val_accuracy, float, "Validation accuracy should be a float")

    def test_testing_step(self):
        self.trainer.test()  # Should print test results without raising errors

    # Tests invalid data handling
    def test_incorrect_data_handling(self):
        invalid_loader = torch.utils.data.DataLoader([("invalid_data", "invalid_label")])
        with self.assertRaises(Exception, msg="Trainer did not raise an error for invalid data"):
            self.trainer.evaluate(invalid_loader)

    # Tests model overfitting on a small dataset
    def test_model_overfitting(self):
        print("Running test_model_overfitting...")
        try:
            # Created a small synthetic dataset
            synthetic_data = [
                (torch.randn(3, 64, 64), i % self.num_classes) for i in range(20)
            ]
            train_loader = torch.utils.data.DataLoader(synthetic_data, batch_size=4, shuffle=True)

            self.trainer.train_loader = train_loader
            epochs = 10
            self.trainer.train(epochs=epochs)

            # Evaluating the training accuracy
            train_loss, train_accuracy = self.trainer.evaluate(train_loader)
            self.assertGreaterEqual(
                train_accuracy, 0.95,
                "Model failed to overfit: Training accuracy did not reach 95%"
            )

            print(f"Test passed! Training accuracy: {train_accuracy:.4f}")
        except Exception as e:
            self.fail(f"test_model_overfitting failed with error: {e}")


if __name__ == '__main__':
    unittest.main()
