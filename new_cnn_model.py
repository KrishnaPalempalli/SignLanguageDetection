import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# this sets a random seed for reproducibility across runs
torch.manual_seed(0)

# this defines the transformations to preprocess images
transform_pipeline = transforms.Compose(
    [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)

# Loads in the dataset and then applies the transformations that were defined above
data_path = "asl_alphabet_train"
dataset = datasets.ImageFolder(data_path, transform=transform_pipeline)

# Splits the dataset as 70% training, 10% validation, 20% testing subsets
train_size = int(0.7 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_data, val_data, test_data = random_split(
    dataset, [train_size, val_size, test_size]
)

# these are data holders for batching data during training, validation and testing
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)


# this define the CNN model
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
            512, len(dataset.classes)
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
epochs = 10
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
    model.eval()  # first sets the model to evaluation mode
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