"""
Random Forest Lab

Will Martin
Section 2
11/2/2025
"""
from platform import uname
import math
import graphviz
import os
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from uuid import uuid4
import random
from time import perf_counter as time

# Problem 1
class Question:
    """Questions to use in construction and display of Decision Trees.
    Attributes:
        column (int): which column of the data this question asks
        value (int/float): value the question asks about
        features (str): name of the feature asked about
    Methods:
        match: returns boolean of if a given sample answered T/F"""

    def __init__(self, column, value, feature_names):
        self.column = column
        self.value = value
        self.features = feature_names[column]

    def match(self, sample):
        """Returns T/F depending on how the sample answers the question
        Parameters:
            sample ((n,), ndarray): New sample to classify
        Returns:
            (bool): How the sample compares to the question"""
        # Return a true or false for sample compared to the value
        return sample[self.column] >= self.value

    def __repr__(self):
        return "Is %s >= %s?" % (self.features, str(float(self.value)))

def partition(data, question):
    """Splits the data into left (true) and right (false)
    Parameters:
        data ((m,n), ndarray): data to partition
        question (Question): question to split on
    Returns:
        left ((j,n), ndarray): Portion of the data matching the question
        right ((m-j, n), ndarray): Portion of the data NOT matching the question
    """
    # Use the question class to answer
    left = data[data[:, question.column] >= question.value, :]
    right = data[data[:, question.column] < question.value, :]
    return left, right


# Helper function
def num_rows(array):
    """ Returns the number of rows in a given array """
    if array is None:
        return 0
    elif len(array.shape) == 1:
        return 1
    else:
        return array.shape[0]

# Helper function
def class_counts(data):
    """ Returns a dictionary with the number of samples under each class label
        formatted {label : number_of_samples} """
    if len(data.shape) == 1:  # If there's only one row
        return {data[-1]: 1}
    # Create a dictionary  with unique values as keys and the counts as values
    unique, counts = np.unique(data[:, -1], return_counts=True)
    return dict(zip(unique, counts))


# Helper function
def gini(data):
    """Return the Gini impurity of given array of data.
    Parameters:
        data (ndarray): data to examine
    Returns:
        (float): Gini impurity of the data"""
    counts = class_counts(data)
    N = num_rows(data)
    impurity = 1
    for lbl in counts:
        prob_of_lbl = counts[lbl] / N
        impurity -= prob_of_lbl**2
    return impurity


def info_gain(data, left, right):
    """Return the info gain of a partition of data.
    Parameters:
        data (ndarray): the unsplit data
        left (ndarray): left split of data
        right (ndarray): right split of data
    Returns:
        (float): info gain of the data"""
    n_left = num_rows(left)
    n_right = num_rows(right)
    n_total = n_left + n_right
    if n_total == 0:
        return 0.0
    p_left = n_left / n_total
    return gini(data) - p_left * gini(left) - (1 - p_left) * gini(right)


# Problem 2, Problem 6
def find_best_split(data, feature_names, min_samples_leaf=5, random_subset=False):
    """Find the optimal split
    Parameters:
        data (ndarray): Data in question
        feature_names (list of strings): Labels for each column of data
        min_samples_leaf (int): minimum number of samples per leaf
        random_subset (bool): for Problem 6
    Returns:
        (float): Best info gain
        (Question): Best question"""
    bestg = 0.0
    bestq = None

    # we exclude the label column
    num_features = data.shape[1] - 1

    # choose which feature columns to consider
    if random_subset:
        k = max(1, int(math.floor(math.sqrt(num_features))))
        cols = np.random.choice(num_features, size=k, replace=False)
    else:
        cols = range(num_features)

    options = feature_names[:-1]

    for col in cols:
        split_ops = np.unique(data[:, col])
        for op in split_ops:
            split_q = Question(column=col, value=op, feature_names=options)
            left, right = partition(data, split_q)
            if num_rows(left) < min_samples_leaf or num_rows(right) < min_samples_leaf:
                continue
            gain = info_gain(data, left, right)
            if gain > bestg:
                bestg = gain
                bestq = split_q
    return bestg, bestq

# Problem 3
class Leaf:
    """Tree leaf node
    Attribute:
        prediction (dict): Dictionary of labels at the leaf"""
    def __init__(self, data):
        # Reuse class_counts helper
        self.prediction = class_counts(data)

class Decision_Node:
    """Tree node with a question
    Attributes:
        question (Question): Question associated with node
        left (Decision_Node or Leaf): child branch
        right (Decision_Node or Leaf): child branch"""
    def __init__(self, question, left, right):
        self.question = question
        self.left = left
        self.right = right


# Problem 4
def build_tree(data, feature_names, min_samples_leaf=5, max_depth=4,
               current_depth=0, random_subset=False):
    """Build a classification tree using the classes Decision_Node and Leaf
    Parameters:
        data (ndarray)
        feature_names(list or array)
        min_samples_leaf (int): minimum allowed number of samples per leaf
        max_depth (int): maximum allowed depth
        current_depth (int): depth counter
        random_subset (bool): whether or not to train on a random subset of features
    Returns:
        Decision_Node (or Leaf)"""
    # Stop if under minimum samples
    if num_rows(data) < 2 * min_samples_leaf:
        return Leaf(data)

    bestg, bestq = find_best_split(
        data, feature_names, min_samples_leaf=min_samples_leaf,
        random_subset=random_subset
    )

    # Stop if no improvement or at max depth
    if bestg == 0 or bestq is None or current_depth >= max_depth:
        return Leaf(data)

    left, right = partition(data, bestq)
    l = build_tree(left, feature_names, min_samples_leaf=min_samples_leaf,
                   max_depth=max_depth, current_depth=current_depth+1,
                   random_subset=random_subset)
    r = build_tree(right, feature_names, min_samples_leaf=min_samples_leaf,
                   max_depth=max_depth, current_depth=current_depth+1,
                   random_subset=random_subset)
    return Decision_Node(bestq, l, r)

# Problem 5
def predict_tree(sample, my_tree):
    """Predict the label for a sample given a pre-made decision tree
    Parameters:
        sample (ndarray): a single sample
        my_tree (Decision_Node or Leaf): a decision tree
    Returns:
        Label to be assigned to new sample"""
    # Stop if we are at a leaf
    if isinstance(my_tree, Leaf):
        return max(my_tree.prediction, key=my_tree.prediction.get)
    # Continue for each node, parsing through by decision
    if my_tree.question.match(sample):
        return predict_tree(sample, my_tree.left)
    else:
        return predict_tree(sample, my_tree.right)

def analyze_tree(dataset, my_tree):
    """Test how accurately a tree classifies a dataset
    Parameters:
        dataset (ndarray): Labeled data with the labels in the last column
        tree (Decision_Node or Leaf): a decision tree
    Returns:
        (float): Proportion of dataset classified correctly"""
    nsamples = num_rows(dataset)
    ncorrect = 0
    for s in dataset:
        if predict_tree(s, my_tree) == s[-1]:
            ncorrect += 1
    return ncorrect / nsamples


# Problem 6
def predict_forest(sample, forest):
    """Predict the label for a new sample, given a random forest
    Parameters:
        sample (ndarray): a single sample
        forest (list): a list of decision trees
    Returns:
        Label to be assigned to new sample"""
    labels = [predict_tree(sample, tree) for tree in forest]
    # majority vote
    return max(set(labels), key=labels.count)

def analyze_forest(dataset, forest):
    """Test how accurately a forest classifies a dataset
    Parameters:
        dataset (ndarray): Labeled data with the labels in the last column
        forest (list): list of decision trees
    Returns:
        (float): Proportion of dataset classified correctly"""
    nsamples = num_rows(dataset)
    correct = 0
    for sample in dataset:
        if predict_forest(sample, forest) == sample[-1]:
            correct += 1
    return correct / nsamples
            

# Problem 7
def prob7():
    """ Using the file parkinsons.csv, return three tuples of floats. For tuples 1 and 2,
        randomly select 130 samples; use 100 for training and 30 for testing.
        For tuple 3, use the entire dataset with an 80-20 train-test split.
        Tuple 1:
            a) Your accuracy in a 5-tree forest with min_samples_leaf=15
                and max_depth=4
            b) The time it took to run your 5-tree forest
        Tuple 2:
            a) Scikit-Learn's accuracy in a 5-tree forest with
                min_samples_leaf=15 and max_depth=4
            b) The time it took to run that 5-tree forest
        Tuple 3:
            a) Scikit-Learn's accuracy in a forest with default parameters
            b) The time it took to run that forest with default parameters
    """
    # Load in the data using relative paths
    data = np.loadtxt('parkinsons.csv', delimiter=',', dtype=float, comments=None)
    feats = np.loadtxt('parkinsons_features.csv', delimiter=',', dtype=str, comments=None)

    # Cut out the participant ID
    data = data[:, 1:]
    feats = feats[1:]

    # Shuffle the data
    np.random.shuffle(data)

    # ----- Tuple 1: our 5-tree forest -----
    subset = data[:130, :]
    train = subset[:100, :]
    test = subset[100:, :]

    t0 = time()
    custom_forest = [build_tree(train, feats, 15, 4, random_subset=True) for _ in range(5)]
    acc1 = analyze_forest(test, custom_forest)
    t1 = time() - t0

    # ----- Tuple 2: sklearn 5-tree forest -----
    t2 = time()
    skl = RandomForestClassifier(n_estimators=5, max_depth=4, min_samples_leaf=15)
    skl.fit(train[:, :-1], train[:, -1])
    acc2 = skl.score(test[:, :-1], test[:, -1])
    t3 = time() - t2

    # ----- Tuple 3: sklearn default forest on full dataset -----
    n = len(data)
    cutoff = int(0.8 * n)
    train_full, test_full = data[:cutoff], data[cutoff:]

    t4 = time()
    big_skl = RandomForestClassifier()
    big_skl.fit(train_full[:, :-1], train_full[:, -1])
    acc3 = big_skl.score(test_full[:, :-1], test_full[:, -1])
    t5 = time() - t4
    
    return (float(acc1), float(t1)), (float(acc2), float(t3)), (float(acc3), float(t5))

## Code to draw a tree
def draw_node(graph, my_tree):
    """Helper function for drawTree"""
    node_id = uuid4().hex
    # If it's a leaf, draw an oval and label with the prediction
    if hasattr(my_tree, "prediction"):
        graph.node(node_id, shape="oval", label="%s" % my_tree.prediction)
        return node_id
    else:  # If it's not a leaf, make a question box
        graph.node(node_id, shape="box", label="%s" % my_tree.question)
        left_id = draw_node(graph, my_tree.left)
        graph.edge(node_id, left_id, label="T")
        right_id = draw_node(graph, my_tree.right)
        graph.edge(node_id, right_id, label="F")
        return node_id

def draw_tree(my_tree, filename='Digraph'):
    """Draws a tree"""
    # Remove the files if they already exist
    for file in [f'{filename}.gv', f'{filename}.gv.pdf']:
        if os.path.exists(file):
            os.remove(file)
    graph = graphviz.Digraph(comment="Decision Tree")
    draw_node(graph, my_tree)
    in_wsl = 'microsoft-standard' in uname().release
    if in_wsl:
        graph.render(f'{filename}.gv', view=False)
        os.system(f'cmd.exe /C start {filename}.gv.pdf')
    else:
        graph.render(view=True)

if __name__ == "__main__":
    print(prob7())
