import os
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import random
import numpy as np

# we set up the device for computation
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
print(f"Using device: {device}")


# we set random seeds for reproducibility and ensurs results are consistent across runs
# by fixing random number generation across libraries.
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = (
        True  # here we ensure consistent results but may reduce training speed
    )
    torch.backends.cudnn.benchmark = (
        False  # this disaables optimization heuristics to keep results deterministic
    )


# here we start by initializng a random seed
set_seed(42)


# this is a dataset class for handling preprocessed video data
class PreprocessedVideoDataset(Dataset):
    """
    Handles loading and accessing preprocessed video data saved as .pkl files.
    """

    def __init__(self, data_paths, class_to_idx):
        self.data_paths = data_paths
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.data_paths)  # we count and return number of samples

    def __getitem__(self, idx):
        # to get item we load features and labels from a .pkl file
        file_path = self.data_paths[idx]
        with open(file_path, "rb") as f:
            features, label = pickle.load(f)

        # we first verify if label exists in the mapping and we then mab label to its corresponding index
        if label not in self.class_to_idx:
            raise ValueError(
                f"Label '{label}' not found in class_to_idx mapping. File: {file_path}"
            )

        label_idx = self.class_to_idx[label]
        return features, label_idx


# here we define an LSTM-based model for temporal sequence classification
class LSTMClassifier(nn.Module):
    """
    Long Short-Term Memory (LSTM) network for classifying sequences of features.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Linear(
            hidden_dim, output_dim
        )  # we map the final LSTM hidden state to class scores

    def forward(self, x):
        """
        Forward pass: processes input sequences and outputs class predictions.
        """
        lstm_out, _ = self.lstm(
            x
        )  # LSTM returns all hidden states and the final state (ignored here)
        last_hidden = lstm_out[
            :, -1, :
        ]  # we use only the last hidden state for classification
        output = self.fc(last_hidden)
        return output


# this function splits the dataset into training, validation, and testing subsets
def split_dataset_fixed(data_paths, class_to_idx):
    """
    We split the dataset such that each class contributes:
    - One sample for validation
    - One sample for testing
    - Remaining samples for training
    """
    idx_to_class = {idx: class_name for class_name, idx in class_to_idx.items()}
    train_paths, val_paths, test_paths = [], [], []

    for class_idx, class_name in idx_to_class.items():
        class_files = []
        for path in data_paths:
            with open(path, "rb") as f:
                try:
                    # we load the data and verify its structure
                    data = pickle.load(f)
                    if not isinstance(data, tuple) or len(data) != 2:
                        raise ValueError(f"Unexpected data format: {data} in {path}")
                    features, label = data
                    if label == class_name:
                        class_files.append(path)
                except Exception as e:
                    print(f"Error processing file {path}: {e}")

        # we ensure we have sufficient samples for this class and enough for training and testing
        print(f"Class '{class_name}' has {len(class_files)} files.")

        if len(class_files) < 2:
            print(f"Warning: Class '{class_name}' has fewer than 2 files. Skipping.")
            continue

        # we assign one sample for validation and one for testing and the remaining go to training
        val_paths.append(class_files.pop(0))
        test_paths.append(class_files.pop(0))
        train_paths.extend(class_files)

    return train_paths, val_paths, test_paths


# this function trains the actual LSTM model
def train_model(model, train_loader, criterion, optimizer, device, num_epochs):
    """
    Trains the model using the provided DataLoader.
    """
    model.train()  # we first set the model to training mode
    for epoch in range(num_epochs):
        running_loss, correct, total = 0.0, 0, 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)

            optimizer.zero_grad()  # we clear up the previous gradients
            outputs = model(features)  # Forward pass then comput loss
            loss = criterion(outputs, labels)
            loss.backward()  # Backward pass then update model parameters
            optimizer.step()

            # we then update the metrics
            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        print(
            f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%"
        )


# we have this function to evaluate the model on a dataset
def evaluate_model(model, data_loader, criterion, device, split_name="Validation"):
    """
    Evaluates the model on the provided dataset and calculates loss and accuracy.
    """
    model.eval()  # set to evaluation mode
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    # we print out the results of the loss and accuracy
    print(f"{split_name} Loss: {avg_loss:.4f}, {split_name} Accuracy: {accuracy:.2f}%")
    return avg_loss, accuracy


# we have this function to calculate class distribution in a dataset
def get_class_distribution(dataset):
    """
    Calculates the number of samples per class in the dataset.
    """
    labels = [label for _, label in dataset]
    return Counter(labels)


# this is the main script
if __name__ == "__main__":
    # the parameters for training
    data_dir = "./preprocessed_data_lstm"
    batch_size = 8
    num_epochs = 25
    learning_rate = 0.0001
    hidden_dim = 256

    # we first start by loading the class-to-index mapping
    with open(os.path.join(data_dir, "class_to_idx.pkl"), "rb") as f:
        class_to_idx = pickle.load(f)
    data_paths = [
        os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".pkl")
    ]

    # we split the dataset into training, validation, and testing subsets
    train_paths, val_paths, test_paths = split_dataset_fixed(data_paths, class_to_idx)

    # here we create datasets and DataLoaders for each split
    train_dataset = PreprocessedVideoDataset(train_paths, class_to_idx)
    val_dataset = PreprocessedVideoDataset(val_paths, class_to_idx)
    test_dataset = PreprocessedVideoDataset(test_paths, class_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # we then initialize the LSTM model
    input_dim = 512  # Should match the dimension of input features
    output_dim = len(class_to_idx)
    lstm_model = LSTMClassifier(input_dim, hidden_dim, output_dim).to(device)

    # here we set up loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=learning_rate)

    print("Starting training...")
    train_model(lstm_model, train_loader, criterion, optimizer, device, num_epochs)

    print("Validating model...")
    evaluate_model(lstm_model, val_loader, criterion, device, split_name="Validation")

    print("Testing model...")
    evaluate_model(lstm_model, test_loader, criterion, device, split_name="Test")