import os
from torchvision import transforms
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import glob
import cv2
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# LOGGING FUNCTIONALITY
import logging

# Set up logging to log both to a file and the console
logging.basicConfig(
    filename="program_log.txt",
    level=logging.INFO,  # Logging level set to INFO
    format="%(asctime)s - %(levelname)s - %(message)s",
)

class PrintLogger:
    def __init__(self):
        self.console = True  # Enable/disable console output if needed

    def write(self, message):
        message = message.strip()
        if message:
            logging.info(message)
            if self.console:
                sys.__stdout__.write(message + "\n")

    def flush(self):
        pass

import sys
sys.stdout = PrintLogger()
sys.stderr = PrintLogger()

device = torch.device("mps" if torch.mps.is_available() else "cpu")
print(f"Using device: {device}")

class ASLVideoDataset(Dataset):
    def __init__(self, video_list, transform=None):
        self.video_list = video_list
        self.transform = transform
        self.classes = self._get_classes(video_list)
        self.num_classes = len(self.classes)

    def _get_classes(self, video_list):
        # Extracted unique class labels and return a sorted list for consistent indexing
        return sorted(list(set(label for _, label in video_list)))

    def _extract_last_frame(self, video_path):
        cap = cv2.VideoCapture(video_path)
        # Error handling in case video file can't be opened
        if not cap.isOpened():
            print(f"Warning: Unable to open video file {video_path}")
            return None

        frame = None
        while cap.isOpened():
            ret, temp_frame = cap.read()
            if not ret:
                break
            frame = temp_frame
        cap.release()

        if frame is None:
            print(f"Warning: No frames found in video {video_path}")
            return None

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

transform_pipeline = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

video_dataset_path = "asl_video_dataset/SL"

total_classes = len([d for d in os.listdir(video_dataset_path) if os.path.isdir(os.path.join(video_dataset_path, d))])

print(f"Total classes: {total_classes}")
classwise_data = {}
for class_dir in os.listdir(video_dataset_path):
    class_path = os.path.join(video_dataset_path, class_dir)
    if os.path.isdir(class_path):
        video_files = glob.glob(os.path.join(class_path, "*.mp4"))
        classwise_data[class_dir] = video_files

# Splits the dataset by class, with 70% training, 10% validation, and 20% testing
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


# This defines the CNN model
class ASLCNN(nn.Module):
    def __init__(self):
        super(ASLCNN, self).__init__()
        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=1
        )  # these convolutional layers learn the image features
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        # have fully connected layers for classification
        self.dropout = nn.Dropout(p=0.3)  # Dropout layer to reduce overfitting
        self.fc1 = nn.Linear(64 * 32 * 32, 512)
        self.fc2 = nn.Linear(
            512, total_classes
        )  # this is the output layer based on number of classes

    def forward(self, x):
        # starts off by passing data through convolutional and pooling layers
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        # after it then flattens the output for fully connected layers
        x = x.view(-1, 64 * 32 * 32)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))  # these two lines goes through fully connected layers
        x = self.fc2(x)
        return x


# here we initialize the model, loss, and optimizer
model = ASLCNN().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# Training loop
epochs = 1
best_val_loss = float("inf")
patience = 3
early_stop_counter = 0

for epoch in range(epochs):
    # getting into training
    model.train()  # starts off by stting the model to training mode
    # from here this loop  moves the data to the selected device, resets
    # the gradients, computes the loss, backpropogates the gradients and then updates the model weights
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)  # Forward pass
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

    # Validation loop which evaluates model performance on validation set
    model.eval() 
    val_loss = 0
    correct_predictions = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            # this portion gets model predictions, computes validation loss, and calculates the number of correct predictions
            outputs = model(images)
            val_loss += loss_function(outputs, labels).item()
            predicted_labels = outputs.argmax(dim=1, keepdim=True)
            correct_predictions += (
                predicted_labels.eq(labels.view_as(predicted_labels)).sum().item()
            )
    # this displays the epoch results
    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = correct_predictions / len(val_data)
    print(
        f"Epoch {epoch+1}, Validation Loss: {avg_val_loss:.4f}, Accuracy: {val_accuracy:.4f}"
    )

    # this checks for early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        early_stop_counter = 0
    else:
        early_stop_counter += 1
        if early_stop_counter >= patience:
            print("Early stopping triggered.")
            break

    # this steps the learning rate scheduler
    scheduler.step()

# Test evaluation
print("\nStarting test evaluation...")
model.eval()
test_loss = 0
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        test_loss += loss_function(outputs, labels).item()
        pred = outputs.argmax(dim=1, keepdim=True)
        correct += pred.eq(labels.view_as(pred)).sum().item()

# here we calculate and print test loss and accuracy
avg_test_loss = test_loss / len(test_loader)
test_accuracy = correct / len(test_data)
print(f"Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
