import pickle
import contextlib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# With this, we can load the data (features and other information that was extracted when we processed images from our dataset before) 
# that was saved as a pickle file referenced by name to use for our random forest model, and we format the data in an array format.
def load_processed_data(name):
    with open(name, 'rb') as data_file:
        data = pickle.load(data_file)
    return np.array(data)

# With this, we are encoding the different labels/classes that we have like A, B, C, etc. for the training and testing into integers
# and we need y_train and y_test to be flattened.
def encoding(y_train, y_test):
    label_encoding = LabelEncoder()
    y_train_encoded = label_encoding.fit_transform(y_train.ravel())  
    y_test_encoded = label_encoding.transform(y_test.ravel())  
    return y_train_encoded, y_test_encoded, label_encoding

# We are saving the model that is trained to use the model later when we are doing the live detection system.
def save_model(model, file_name):
    with open(file_name, 'wb') as f:
        pickle.dump(model, f)

# With this, we basically combine the data (features and other information that was extracted when we processed images through 
# corresponding feature_extraction.py before) for both the alphabets dataset and the numbers dataset into one training and testing set
# and return the combined datasets.
def combine_datasets(a_train_x, a_train_y, a_test_x, a_test_y, n_train_x, n_train_y, n_test_x, n_test_y):
    alphabets_x_train = load_processed_data(a_train_x)
    alphabets_y_train = load_processed_data(a_train_y)
    alphabets_x_test = load_processed_data(a_test_x)
    alphabets_y_test = load_processed_data(a_test_y)
    numbers_x_train = load_processed_data(n_train_x)
    numbers_y_train = load_processed_data(n_train_y)
    numbers_x_test = load_processed_data(n_test_x)
    numbers_y_test = load_processed_data(n_test_y)

    combined_x_train = np.concatenate((alphabets_x_train, numbers_x_train), axis=0)
    combined_y_train = np.concatenate((alphabets_y_train, numbers_y_train), axis=0)
    combined_x_test = np.concatenate((alphabets_x_test, numbers_x_test), axis=0)
    combined_y_test = np.concatenate((alphabets_y_test, numbers_y_test), axis=0)

    return combined_x_train, combined_y_train, combined_x_test, combined_y_test

# With this, we are basically training and testing a Random Forest model. So the first thing we do
# is basically get the combined training and testing sets using the above funtion and then get the 
# integer encoding for the labels. After this, we actaully use the RandomForestClassifier model from 
# sklearn library and pass in the following parameters: we want 100 trees in our Random Forest model each with
# a maximum depth of 15 levels, so we have n_estimators=100 and max_depth=15. We train this model with the training data
# and then save the model as Random_Forest_Model.pkl to use it later for live detection. Then we test the Random Forest model on the test set
# and calculate the accuracy and classification report and save the results to the Decision_Tree_And_Random_Forest_Results.txt for future reference.
def train_and_test_random_forest(x_train, y_train, x_test, y_test, y_train_encoded, y_test_encoded, label_encoding):
    with open('Decision_Tree_And_Random_Forest_Results.txt', 'a') as f:
        with contextlib.redirect_stdout(f):
            print("\n--- Random Forest Results ---")
            print("\nTraining the Random Forest Model")
            random_forest_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
            random_forest_model.fit(x_train, y_train_encoded)
            save_model({'model': random_forest_model, 'label_encoding': label_encoding}, 'Random_Forest_Model.pkl')
            print("\nDone training the Random Forest Model")
            print("\nTesting the Random Forest Model")
            predictions = random_forest_model.predict(x_test)
            print("\nDone testing the Random Forest Model")
            accuracy = accuracy_score(y_test_encoded, predictions)
            print(f'\nRandom Forest Test Accuracy: {accuracy * 100:.2f}%')
            print("\nClassification Report:")
            print(classification_report(y_test_encoded, predictions))

# We actually call the above functions to train and test the Random Forest Model
x_train, y_train, x_test, y_test = combine_datasets('train_data_x.pkl', 'train_data_y.pkl', 'test_data_x.pkl', 'test_data_y.pkl', 'numbers_train_data_x.pkl', 'numbers_train_data_y.pkl', 'numbers_test_data_x.pkl', 'numbers_test_data_y.pkl')
y_train_encoded, y_test_encoded, label_encoding = encoding(y_train, y_test)
train_and_test_random_forest(x_train, y_train, x_test, y_test, y_train_encoded, y_test_encoded, label_encoding)