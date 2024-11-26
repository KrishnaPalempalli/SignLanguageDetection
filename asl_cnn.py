import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report

# We set the device to mps if it is available for faster running of our model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# We defines a custom dataset for loading preprocessed optical flow data.
# The inputs are basically data, which is a list of tuples, where each tuple contains 
# (optical flow tensors, class label) and class_to_idx, which is a dictionary mapping class names 
# to numerical indices. We output a pair, which is just (optical flow tensor, class label).
# We average across all frames in a sample to avoid the temporal dimension.
class OpticalFlowDataset(Dataset):
    def __init__(self, data, class_to_idx):
        self.data = data
        self.class_to_idx = class_to_idx
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        flows, label = self.data[idx]
        flows = torch.mean(flows, dim=0)
        if isinstance(label, str):
            label_idx = self.class_to_idx[label]
        else:
            label_idx = label
        label_tensor = torch.tensor(label_idx, dtype=torch.long)
        return flows, label_tensor

# Below, is our CNN model, which is very similarly defined to our CNN model from before.
# The CNN model architecture has two convolutional layers with ReLU activation and max-pooling, 
# a fully connected layer with 512 units, dropout for regularization and a final output 
# layer with num_classes units for classification.
class ASLFlowCNN(nn.Module):
    def __init__(self, num_classes):
        super(ASLFlowCNN, self).__init__()
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * (128 // 4) * (128 // 4), 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(p=0.3)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# We setup directories to store the log information.
log_dir = './processed_data_optical_flow'
os.makedirs(log_dir, exist_ok=True)
train_log_file = os.path.join(log_dir, 'cnn_training_logs.txt')
test_log_file = os.path.join(log_dir, 'cnn_test_logs.txt')

# We initialize the log files
with open(train_log_file, mode='w') as f:
    f.write("Training Logs\n")
    f.write("Epoch\tLoss\tAccuracy\n")
with open(test_log_file, mode='w') as f:
    f.write("Testing Logs\n")
    f.write("Loss\tAccuracy\n")

# Below, is our main call for everything, where we load the data, do the training and testing.
if __name__ == "__main__":
    # We load the preprocessed optical flow data for training and testing.
    print("Loading preprocessed data...")
    with open('./processed_data_optical_flow/train_data.pkl', "rb") as f:
        train_data = pickle.load(f)
    with open('./processed_data_optical_flow/test_data.pkl', "rb") as f:
        test_data = pickle.load(f)
    with open('./processed_data_optical_flow/class_to_idx.pkl', "rb") as f:
        class_to_idx = pickle.load(f)
    num_classes = len(class_to_idx)
    # We creates PyTorch DataLoaders for the training and testing datasets based on the custom dataste
    # stuff that we defined above, and this allows us to do efficient mini-batch processing during training and evaluation.
    train_dataset = OpticalFlowDataset(train_data, class_to_idx)
    test_dataset = OpticalFlowDataset(test_data, class_to_idx)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # We initialize the CNN model for ASL recognition and we definee the loss function 
    # (CrossEntropyLoss for multi-class classification) and optimizer (Adam) that we will use.
    print("Initializing model...")
    model = ASLFlowCNN(num_classes=num_classes).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # We train the CNN model over multiple epochs. For each epoch, we loop through batches of training data,
    # compute the loss and update the model's parameters using backpropagation, track total loss and 
    # accuracy over the epoch, and log training metrics to .txt file
    print("Training model...")
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        for flows, labels in train_loader:
            flows, labels = flows.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(flows)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct_predictions += (preds == labels).sum().item()
            total_samples += labels.size(0)
        avg_loss = total_loss / len(train_loader)
        train_accuracy = correct_predictions / total_samples
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {train_accuracy * 100:.2f}%")
        with open(train_log_file, mode='a') as f:
            f.write(f"{epoch + 1}\t{avg_loss:.4f}\t{train_accuracy * 100:.2f}%\n")

    # We evaluate/test the trained CNN model on the test dataset. So the input is the Testing DataLoader 
    # containing optical flow tensors and labels. We output average test loss and accuracy across all test samples.
    # We also log testing metrics to .txt file.
    print("Evaluating model on test set...")
    model.eval()
    test_loss = 0
    correct_predictions = 0
    total_samples = 0
    with torch.no_grad():
        for flows, labels in test_loader:
            flows, labels = flows.to(device), labels.to(device)
            outputs = model(flows)
            loss = loss_function(outputs, labels)
            test_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct_predictions += (preds == labels).sum().item()
            total_samples += labels.size(0)
    test_accuracy = correct_predictions / total_samples
    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_accuracy * 100:.2f}%")
    with open(test_log_file, mode='a') as f:
        f.write(f"{avg_test_loss:.4f}\t{test_accuracy * 100:.2f}%\n")

    # We save the trained model's state dictionary to a `.pkl` file to be able to reload the model for the live detection system.
    model_path = os.path.join(log_dir, 'optical_flow_model.pkl')
    with open(model_path, "wb") as f:
        pickle.dump(model.state_dict(), f)