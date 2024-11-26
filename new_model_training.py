import numpy as np
import matplotlib.pyplot as plt
import pickle
from joblib import Parallel, delayed
from operator import itemgetter
from sklearn.metrics import classification_report
from scipy.stats import mode
import contextlib
from sklearn.preprocessing import LabelEncoder

# With this, we can load the data (features and other information that was extracted when we processed images from our dataset before) 
# that was saved as a pickle file referenced by name to use for our decision tree/random forest models, and we format the data in an array format.
def load_processed_data(name):
    with open(name, 'rb') as data_file:
        data = pickle.load(data_file)
    return np.array(data)

# With this, we are encoding the different labels/classes that we have like A, B, C, etc. for the training and testing into integers.
def encoding(y_train, y_test):
    label_encoding = LabelEncoder()
    y_train_encoding = label_encoding.fit_transform(y_train)
    y_test_encoding = label_encoding.transform(y_test)
    return y_train_encoding, y_test_encoding, label_encoding

# With this, we are creating the Tree class that represents the nodes in the tree, so there are six fields:
# cutoff_index represnting the index of the feature to split on, cutoff_value representing the value of the feature we are splitting at, 
# prediction_value representing the prediction at this current node, parent_node representing the parent of the current node, 
# left_subtree representing the left_subtree of the current node, and right_subtree representing the right_subtree of the current node.
class Tree:
    def __init__(self, cutoff_index, cutoff_value, prediction_value, parent_node, left_subtree, right_subtree,):
        self.cutoff_index = cutoff_index
        self.cutoff_value = cutoff_value
        self.prediction_value = prediction_value
        self.parent_node = parent_node
        self.left_subtree = left_subtree
        self.right_subtree = right_subtree

# With this, we are calculating the entropy for a node S in the tree using H(S) = ∑-pi * log(pi), where pi is the probability of label i.
def entropy(y):
    _, counts = np.unique(y, return_counts = True)
    probabilities = counts / len(y)
    log_probabilities = np.log(probabilities + 1e-10)
    entropy = -probabilities * log_probabilities
    total_entropy = np.sum(entropy)
    return total_entropy

# With this, we are calculating the weighted entropy of a split using (|Sl| / |S|) * H(Sl) + (|Sr| / |S|) * H(Sr), where |Sl| and |Sr| represent the 
# number of samples in the left subtree and right subtree respectively and |S| represents the number of total samples before the split.
def weighted_entropy(Sl, Sr):
    Sl_cardinality = len(Sl)
    Sr_cardinality = len(Sr)
    S_cardinality = Sl_cardinality + Sr_cardinality
    Hl = entropy(Sl) if len(Sl) > 0 else 0
    Hr = entropy(Sr) if len(Sr) > 0 else 0
    return (Sl_cardinality / S_cardinality) * Hl + (Sr_cardinality / S_cardinality) * Hr

# With this, we are trying to find the best split (feature, weighted entropy, and feature value to cut) for a specfic dimension of the training data.
def best_dimension_split(dimension, x_train, y_train):
    # We sort the data in the dimension
    sorted_indices = x_train[:, dimension].argsort()
    # We sort the feature values
    sorted_features = x_train[sorted_indices, dimension]
    # We sort the labels
    sorted_labels = y_train[sorted_indices]
    # We initialize loss and cut values and left and right subsets
    best_loss = np.inf
    best_cut = None
    Sl = []
    Sr = sorted_labels
    # We get all the valid indices where we can split by finding if there is significan difference between two consecutive features
    split_indices = np.where(np.abs(np.diff(sorted_features, axis=0)) > np.finfo(float).eps * 100)[0]
    # We set the starting index for every split
    pre_index = 0
    
    for index in split_indices:
        # We update left and right subsets and get the loss
        chosen_labels = sorted_labels[pre_index:index + 1]
        Sl = np.concatenate((Sl, chosen_labels)) 
        Sr = Sr[len(chosen_labels):] 
        loss = weighted_entropy(Sl, Sr)
        # We find the best split
        if  sorted_features[index + 1] != sorted_features[index] and loss < best_loss:
            best_loss = loss
            best_cut = (sorted_features[index] + sorted_features[index + 1]) / 2
        pre_index = index + 1
    
    return best_loss, dimension, best_cut

# With this, we find the best split acroos all the dimensions by calling the previous function in parallel for the dimensions and finding the best feature, cut value, and entropy-based loss for the training data
def best_split(x_train, y_train, n_jobs=-1):
    _, dimensions = x_train.shape
    results = Parallel(n_jobs=n_jobs)(delayed(best_dimension_split)(d, x_train, y_train) for d in range(dimensions))
    best_loss, best_feature, best_cut = min(results, key=itemgetter(0))
    return best_feature, best_cut, best_loss

# With this, we create the CART function for classification purposes using a decision tree which basically works the following way:
# If all the labels in the node are the same, then we are done and return the label. If all the labels in the node are not the same, 
# then we find a split that minimizes the weighted entropy and recurse on the subtrees determined by the split. We basically recurse until one
# of the following happens: all the labels in the node are the same, or the tree reaches the maximum depth, or no further useful splits can be made if 
# all the feature in the node are the same. So we take in the training data and the max depth for the tree, and return a tree structure (the root of the decision tree).
def cart(x_train, y_train, max_depth=np.inf):
    
    def majority_label(y):
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def classification_tree(x_train, y_train, current_depth, max_depth, parent_node):
        number_samples, _ = x_train.shape
        if number_samples == 0:
            return Tree(None, None, None, parent_node, None, None)
        if number_samples == 1:
            return Tree(None, None, y_train.item(), parent_node, None, None)
        if current_depth >= max_depth:
            return Tree(None, None, majority_label(y_train), parent_node, None, None)
        if np.all(np.min(x_train, axis=0) == np.max(x_train, axis=0)):
            return Tree(None, None, majority_label(y_train), parent_node, None, None)
        if len(np.unique(y_train)) == 1:
            return Tree(None, None, majority_label(y_train), parent_node, None, None)
        best_feature, best_cut, best_loss = best_split(x_train, y_train)
        left_indices = x_train[:, best_feature] <= best_cut
        right_indices = x_train[:, best_feature] > best_cut
        if np.size(left_indices) == 0:
            return Tree(None, None, majority_label(y_train), parent_node, None, None)
        if np.size(right_indices) == 0:
            return Tree(None, None, majority_label(y_train), parent_node, None, None)

        treeL = classification_tree(x_train[left_indices], y_train[left_indices], current_depth + 1, max_depth, parent_node)
        treeR = classification_tree(x_train[right_indices], y_train[right_indices], current_depth + 1, max_depth, parent_node)
        subtree_root = Tree(best_feature, best_cut, majority_label(y_train), parent_node, treeL, treeR)
        treeL.parent_node = subtree_root
        treeR.parent_node = subtree_root
        return subtree_root

    return classification_tree(x_train, y_train, 1, max_depth, None)

# With this, we evaluate the decision tree that was created above on the test set and returns the predictions for the test set labels.
# We take in the root of the tree and test set as inputs and recursively go through the tree for every sample, comparing the values, and either
# going to the left subtree or the right subtree and returning the prediction once we get to a leaf node.
def test_tree(root_node, x_test):
    def test_tree_helper(root_node, x_test, index):
        if root_node.left_subtree is None and root_node.right_subtree is None:
            return root_node.prediction_value
        chosen_feature = root_node.cutoff_index
        chosen_value = root_node.cutoff_value
        if x_test[index, chosen_feature] <= chosen_value:
            return test_tree_helper(root_node.left_subtree, x_test, index)
        else:
            return test_tree_helper(root_node.right_subtree, x_test, index)
    length = x_test.shape[0]
    predictions = np.zeros(length)
    for i in range(length):
        predictions[i] = test_tree_helper(root_node, x_test, i)
    return predictions

# We are saving the model that is trained to use the model later when we are doing the live detection system.
def save_model(model, file):
    with open(file, 'wb') as f:
        pickle.dump(model, f)

# With this, we train, test, and evaluate the decision tree by passing in the train and test data to the above functions 
# and getting the predictions for the test set and checking them with the true labels. We store the results in a .txt file.
def train_and_test_decision_tree():
    x_train = load_processed_data('train_data_x.pkl')
    y_train = load_processed_data('train_data_y.pkl')
    x_test = load_processed_data('test_data_x.pkl')
    y_test = load_processed_data('test_data_y.pkl')

    y_train, y_test, _ = encoding(y_train, y_test)

    with open('Decision_Tree_And_Random_Forest_Results.txt', 'a') as f:
        with contextlib.redirect_stdout(f):
            print("\n--- Decision Tree Results ---")
            print("\nTraining the classification decision tree")
            tree = cart(x_train, y_train, max_depth=15)
            save_model(tree, 'Decision_Tree_Model.pkl')
            print("\nDone training the classification decision tree")
            print("\nTesting the classification decision tree")
            predictions = test_tree(tree, x_test)
            print("\nDone testing the classification decision tree")
            accuracy = np.mean(predictions == y_test)
            print(f'\nDecision Tree Test Accuracy: {accuracy * 100:.2f}%')
            print("\nClassification Report:")
            print(classification_report(y_test, predictions))

train_and_test_decision_tree()

# With this, we are building a random forest of trees using bootstrapping. So we take in the training data and the number of trees with max depth of each.
# We build each tree, in parallel, using the previous function and by picking number_samples from the training data with replacement. We output a list of decision trees.
def random_forest(x_train, y_train, number_trees, max_depth=np.inf, n_jobs=-1):
    number_samples, _ = x_train.shape
    selected_indices = [np.random.choice(number_samples, number_samples, replace=True) for _ in range(number_trees)]

    
    def tree_build(i):
        x = x_train[i, :]
        y = y_train[i]
        return cart(x, y, max_depth)
    
    trees = Parallel(n_jobs=n_jobs)(delayed(tree_build)(i) for i in selected_indices)
    return trees

# With this, we are evaluating the random forest by taking in the trees that make it up and the test set. Then we get the predictions
# on the test set from each tree and take the majority label from each tree for each data point as the final prediction and return the final predictions.
# We added parallelization logic to this as well.
def test_forest(trees, x_test, n_jobs=-1):
    original_predictions = Parallel(n_jobs=n_jobs)(delayed(test_tree)(tree, x_test) for tree in trees)
    predictions_transposed = np.transpose(np.array(original_predictions))
    final_predictions, _ = mode(predictions_transposed, axis=1)
    return final_predictions.ravel()

# With this, we train, test, and evaluate the random forest by passing in the train and test data to the above functions.
# We get the predictions for the test set and compare them with the true labels. We store the results in a .txt file.
def train_and_test_random_forest():
    x_train = load_processed_data('train_data_x.pkl')
    y_train = load_processed_data('train_data_y.pkl')
    x_test = load_processed_data('test_data_x.pkl')
    y_test = load_processed_data('test_data_y.pkl')

    y_train, y_test, _ = encoding(y_train, y_test)

    with open('Decision_Tree_And_Random_Forest_Results.txt', 'a') as f:
        with contextlib.redirect_stdout(f):
            print("\n--- Random Forest Results ---")
            print("\nTraining the random forest classification with 3 trees")
            forest_trees = random_forest(x_train, y_train, number_trees=3, max_depth=15, n_jobs=-1)
            save_model(forest_trees, 'Random_Forest_Model.pkl')
            print("\nDone training the random forest classification")
            print("\nTesting the random forest classification")
            predictions = test_forest(forest_trees, x_test)
            print("\nDone testing the random forest classification")
            accuracy = np.mean(predictions == y_test)
            print(f'\nRandom Forest Test Accuracy: {accuracy * 100:.2f}%')
            print("\nClassification Report:")
            print(classification_report(y_test, predictions))

train_and_test_random_forest()


