import os
import cv2
import numpy as np
import mediapipe as mp
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Initialize MediaPipe Hands model
hands = mp.solutions.hands


def load_images_and_labels(
    dataset_path, selected_classes=None, samples_per_class=None, img_size=(64, 64)
):
    """
    This function loads and resizes images from the dataset and returns the images and their corresponding labels.
    """
    images = []
    labels = []
    class_folders = [
        d
        for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ]
    print(f"Class folders found: {class_folders}")

    for label in class_folders:
        if label.startswith("."):
            print(f"Skipping hidden file or folder: {label}")
            continue
        if selected_classes and label not in selected_classes:
            print(f"Skipping {label} because it's not in selected_classes.")
            continue
        print(f"Processing class: {label}")
        class_path = os.path.join(dataset_path, label)
        image_files = [
            f for f in os.listdir(class_path) if f.endswith((".png", ".jpg", ".jpeg"))
        ]
        for filename in image_files[:samples_per_class]:
            img_path = os.path.join(class_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load image: {img_path}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, img_size)
            images.append(img)
            labels.append(label)
    print(f"Total images loaded: {len(images)}")
    return np.array(images), np.array(labels)


def compute_gradients(img):
    """Compute horizontal and vertical gradients using Sobel operator."""
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) * (180 / np.pi) % 180
    return magnitude, angle


def compute_hog_features(images, cell_size=(8, 8), block_size=(2, 2), nbins=9):
    """Extract HOG features from images."""
    hog_features = []
    for img in images:
        magnitude, angle = compute_gradients(img)
        h, w = img.shape
        n_cells_x = w // cell_size[1]
        n_cells_y = h // cell_size[0]
        hist = np.zeros((n_cells_y, n_cells_x, nbins))

        for i in range(n_cells_y):
            for j in range(n_cells_x):
                cell_mag = magnitude[
                    i * cell_size[0] : (i + 1) * cell_size[0],
                    j * cell_size[1] : (j + 1) * cell_size[1],
                ]
                cell_angle = angle[
                    i * cell_size[0] : (i + 1) * cell_size[0],
                    j * cell_size[1] : (j + 1) * cell_size[1],
                ]
                hist[i, j] = np.histogram(
                    cell_angle, bins=nbins, range=(0, 180), weights=cell_mag
                )[0]

        n_blocks_x = n_cells_x - block_size[1] + 1
        n_blocks_y = n_cells_y - block_size[0] + 1
        normalized_blocks = np.zeros(
            (n_blocks_y, n_blocks_x, block_size[0], block_size[1], nbins)
        )

        for i in range(n_blocks_y):
            for j in range(n_blocks_x):
                block = hist[i : i + block_size[0], j : j + block_size[1], :]
                norm_factor = np.sqrt(np.sum(block**2) + 1e-6)
                normalized_blocks[i, j] = block / norm_factor

        hog_features.append(normalized_blocks.ravel())

    return np.array(hog_features)


def extract_mediapipe_features(images):
    """Extract hand key points using MediaPipe."""
    hand_features = []
    with hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5
    ) as hand_model:
        for img in images:
            new_image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            results = hand_model.process(new_image)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    features = [(point.x, point.y) for point in hand_landmarks.landmark]
                    hand_features.append(np.array(features).flatten())
            else:
                hand_features.append(np.zeros(42))  # Fallback if no hand detected

    return np.array(hand_features)


def data_processor(feature_type="mediapipe"):
    """
    Main function to load data, compute features, and save processed data for SVM training.

    Parameters:
    - feature_type (str): Type of features to extract ("hog", "mediapipe", or "both").
    """
    dataset_path = "asl_alphabet_train"

    selected_classes = [
        "A",
        "B",
        "C",
        "D",
        "del",
        "E",
        "F",
        "G",
        "H",
        "I",
        "J",
        "K",
        "L",
        "M",
        "N",
        "nothing",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "space",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
        "Z",
    ]

    images, labels = load_images_and_labels(
        dataset_path, selected_classes, samples_per_class=3000, img_size=(64, 64)
    )

    if len(images) == 0:
        print("No images loaded. Check the dataset paths and class names.")
        return

    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)

    # Choose feature extraction method
    if feature_type == "hog":
        X = compute_hog_features(images)
    elif feature_type == "mediapipe":
        X = extract_mediapipe_features(images)
    elif feature_type == "both":
        hog_features = compute_hog_features(images)
        mediapipe_features = extract_mediapipe_features(images)
        X = np.concatenate((hog_features, mediapipe_features), axis=1)
    else:
        raise ValueError("Invalid feature type. Choose 'hog', 'mediapipe', or 'both'.")

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Save processed data
    with open("svm_data.pkl", "wb") as f:
        pickle.dump((X, labels_encoded, le, scaler), f)
    print("Processed data saved to svm_data.pkl")


if __name__ == "__main__":
    data_processor(feature_type="mediapipe")
