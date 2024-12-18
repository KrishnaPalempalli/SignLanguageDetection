import os
import torch
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import glob
import cv2
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import sys
import logging

# LOGGING FUNCTIONALITY

# Set up logging to log both to a file and the console
logging.basicConfig(
    filename="program_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

class PrintLogger:
    def __init__(self):
        self.console = True

    def write(self, message):
        message = message.strip()
        if message:
            logging.info(message)
            if self.console:
                sys.__stdout__.write(message + "\n")

    def flush(self):
        pass

sys.stdout = PrintLogger()
sys.stderr = PrintLogger()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Custom Dataset for ASL videos to extract the last frame.
class ASLVideoDataset(Dataset):
    def __init__(self, video_list, transform=None):
        self.video_list = video_list
        self.transform = transform
        self.classes = self._get_classes(video_list)
        self.num_classes = len(self.classes)

    def _get_classes(self, video_list):
        return sorted(list(set(label for _, label in video_list)))

    def _extract_last_frame(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        frame = None
        while cap.isOpened():
            ret, temp_frame = cap.read()
            if not ret:
                break
            frame = temp_frame
        cap.release()

        if frame is None:
            raise ValueError(f"No frames found in video file: {video_path}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        return Image.fromarray(frame)


    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, idx):
        video_path, label = self.video_list[idx]
        last_frame = self._extract_last_frame(video_path)
        if last_frame is None:
            raise ValueError(f"Video {video_path} could not be processed.")
        if self.transform:
            last_frame = self.transform(last_frame)
        label_idx = self.classes.index(label)
        return last_frame, torch.tensor(label_idx)

# A reusable class to create train, validation, and test datasets and loaders.
class ASLDatasetManager:
    def __init__(self, base_path, transform=None, batch_size=32, train_split=0.7, val_split=0.1):
        self.base_path = base_path
        self.transform = transform
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split

    def get_subset_classes(self, num_classes):
        all_classes = [d for d in os.listdir(self.base_path) if os.path.isdir(os.path.join(self.base_path, d))]
        if len(all_classes) < num_classes:
            raise ValueError(f"Dataset has only {len(all_classes)} classes, cannot fetch {num_classes}")
        return sorted(random.sample(all_classes, num_classes))  # Randomly select the requested number of classes

    def _split_data(self, classwise_data):
        train_data, val_data, test_data = [], [], []

        for label, videos in classwise_data.items():
            num_videos = len(videos)
            num_train = int(self.train_split * num_videos)
            num_val = int(self.val_split * num_videos)
            num_test = num_videos - (num_train + num_val)

            train_data.extend([(video, label) for video in videos[:num_train]])
            val_data.extend([(video, label) for video in videos[num_train:num_train + num_val]])
            test_data.extend([(video, label) for video in videos[num_train + num_val:]])

        return train_data, val_data, test_data

    def create_datasets(self, num_classes):
        selected_classes = self.get_subset_classes(num_classes)
        classwise_data = {}

        for class_dir in selected_classes:
            class_path = os.path.join(self.base_path, class_dir)
            video_files = glob.glob(os.path.join(class_path, "*.mp4"))
            classwise_data[class_dir] = video_files
        train_data, val_data, test_data = self._split_data(classwise_data)

        train_dataset = ASLVideoDataset(train_data, transform=self.transform)
        val_dataset = ASLVideoDataset(val_data, transform=self.transform)
        test_dataset = ASLVideoDataset(test_data, transform=self.transform)
        return train_dataset, val_dataset, test_dataset

    def create_dataloaders(self, num_classes):
        train_dataset, val_dataset, test_dataset = self.create_datasets(num_classes)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader, test_loader, len(train_dataset), len(val_dataset), len(test_dataset)


transform_pipeline = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# Dataset preparation where we get the videos, split them into their proper datasets
# And we create the DataLoader objects

video_dataset_path = "asl_video_dataset/SL"
total_classes = len([d for d in os.listdir(video_dataset_path) if os.path.isdir(os.path.join(video_dataset_path, d))])

print(f"Total classes: {total_classes}")
classwise_data = {}
for class_dir in os.listdir(video_dataset_path):
    class_path = os.path.join(video_dataset_path, class_dir)
    if os.path.isdir(class_path):
        video_files = glob.glob(os.path.join(class_path, "*.mp4"))
        classwise_data[class_dir] = video_files

train_data, val_data, test_data = [], [], []
for label, videos in classwise_data.items():
    num_videos = len(videos)
    num_train = int(0.7 * num_videos)
    num_val = int(0.1 * num_videos)
    num_test = num_videos - (num_train + num_val)

    train_data.extend([(video, label) for video in videos[:num_train]])
    val_data.extend([(video, label) for video in videos[num_train:num_train + num_val]])
    test_data.extend([(video, label) for video in videos[num_train + num_val:]])

train_dataset = ASLVideoDataset(train_data, transform=transform_pipeline)
val_dataset = ASLVideoDataset(val_data, transform=transform_pipeline)
test_dataset = ASLVideoDataset(test_data, transform=transform_pipeline)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Testing samples: {len(test_dataset)}")

# The CNN model with 2 convolutional layers and 2 fully connected layers
class ASLCNN(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.3):
        super(ASLCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(p=dropout_rate)

        # Implements dynamically calculated dimensions for the first fully connected layer
        self.flattened_dim = None
        self.fc1 = nn.Linear(1, 1)  # Temporary values to initialize fc1
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        if self.flattened_dim is None:
            self.flattened_dim = x.view(x.size(0), -1).size(1)
            self.fc1 = nn.Linear(self.flattened_dim, 512).to(x.device)  # Updates fc1 dynamically
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Training and Testing Class
class ASLModelTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)

    def train(self, epochs=1, patience=3):
        best_val_loss = float("inf")
        early_stop_counter = 0

        for epoch in range(epochs):
            self.model.train()
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.loss_function(outputs, labels)
                loss.backward()
                self.optimizer.step()

            val_loss, val_accuracy = self.evaluate(self.val_loader)
            print(f"Epoch {epoch+1}, Validation Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}")

            # Explicitly reset the model to training mode after evaluation
            self.model.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    print("Early stopping triggered.")
                    break

            self.scheduler.step()

    def evaluate(self, loader):
        self.model.eval()
        loss = 0
        correct_predictions = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss += self.loss_function(outputs, labels).item()
                predicted_labels = outputs.argmax(dim=1, keepdim=True)
                correct_predictions += predicted_labels.eq(labels.view_as(predicted_labels)).sum().item()
        avg_loss = loss / len(loader)
        accuracy = correct_predictions / len(loader.dataset)
        return avg_loss, accuracy

    def test(self):
        print("\nStarting test evaluation...")
        test_loss, test_accuracy = self.evaluate(self.test_loader)
        print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

    # Helper function that performs grid search over hyperparameters
    # Iterates over learning rates, dropout rates, batch sizes, and optimizers to find best config
    def grid_search(self, n_classes, train_data, val_data, learning_rates, dropout_rates, batch_sizes, optimizers, epochs=5):
        best_accuracy = 0
        best_params = {}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Starting Grid Search with Gradient Descent Variants...\n")
        for lr in learning_rates:
            for dropout in dropout_rates:
                for batch_size in batch_sizes:
                    for optimizer_name in optimizers:
                        print(f"Training with lr={lr}, dropout={dropout}, batch_size={batch_size}, optimizer={optimizer_name}")

                        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
                        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

                        model = ASLCNN(num_classes=n_classes, dropout_rate=dropout).to(device)
                        if optimizer_name == "Adam":
                            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
                        elif optimizer_name == "SGD":
                            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
                        elif optimizer_name == "RMSprop":
                            optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)

                        criterion = torch.nn.CrossEntropyLoss()

                        for epoch in range(epochs):
                            model.train()
                            for images, labels in train_loader:
                                images, labels = images.to(device), labels.to(device)
                                optimizer.zero_grad()
                                outputs = model(images)
                                loss = criterion(outputs, labels)
                                loss.backward()
                                optimizer.step()

                        model.eval()
                        total = 0
                        correct = 0
                        with torch.no_grad():
                            for images, labels in val_loader:
                                images, labels = images.to(device), labels.to(device)
                                outputs = model(images)
                                _, preds = torch.max(outputs, 1)
                                correct += (preds == labels).sum().item()
                                total += labels.size(0)

                        val_accuracy = correct / total
                        print(f"Validation Accuracy: {val_accuracy:.4f}")

                        if val_accuracy > best_accuracy:
                            best_accuracy = val_accuracy
                            best_params = {"lr": lr, "dropout": dropout, "batch_size": batch_size, "optimizer": optimizer_name}
                            torch.save(model.state_dict(), "best_model.pt")

        print("\nGrid Search Complete!")
        print(f"Best Validation Accuracy: {best_accuracy:.4f}")
        print(f"Best Parameters: {best_params}")

        return {"best_params": best_params, "best_accuracy": best_accuracy}