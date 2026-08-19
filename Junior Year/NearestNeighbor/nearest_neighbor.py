# nearest_neighbor.py
"""Volume 2: Nearest Neighbor Search.
Will Martin
Section 2
11/4/2024
"""

import numpy as np
from scipy import stats
from scipy import linalg as la
from scipy.spatial import KDTree

# Problem 1
def exhaustive_search(X, z):
    """Solve the nearest neighbor search problem with an exhaustive search.

    Parameters:
        X ((m,k) ndarray): a training set of m k-dimensional points.
        z ((k, ) ndarray): a k-dimensional target point.

    Returns:
        ((k,) ndarray) the element (row) of X that is nearest to z.
        (float) The Euclidean distance from the nearest neighbor to z.
    """
    dist = np.sqrt(np.sum((X-z)**2, axis=1)) #find the distance and normalize
    min_i = np.argmin(dist) #take the min of the array
    x_star = X[min_i] #find the min value
    d_star = dist[min_i] #distance to the min

    return x_star, d_star



# Problem 2: Write a KDTNode class.
class KDTNode:
    """Node class for K-D Trees.

    Attributes:
        left (KDTNode): a reference to this node's left child.
        right (KDTNode): a reference to this node's right child.
        value ((k,) ndarray): a coordinate in k-dimensional space.
        pivot (int): the dimension of the value to make comparisons on.
    """
    def __init__(self, x):
        if not isinstance(x, np.ndarray): #check if it is an array
            raise TypeError("Not a numpy array")
        self.value = x #initialize all of the attributes
        self.left = None
        self.right = None
        self.pivot = None

# Problems 3 and 4
class KDT:
    """A k-dimensional binary tree for solving the nearest neighbor problem.

    Attributes:
        root (KDTNode): the root node of the tree. Like all other nodes in
            the tree, the root has a NumPy array of shape (k,) as its value.
        k (int): the dimension of the data in the tree.
    """
    def __init__(self):
        """Initialize the root and k attributes."""
        self.root = None
        self.k = None

    def find(self, data):
        """Return the node containing the data. If there is no such node in
        the tree, or if the tree is empty, raise a ValueError.
        """
        def _step(current):
            """Recursively step through the tree until finding the node
            containing the data. If there is no such node, raise a ValueError.
            """
            if current is None:                     # Base case 1: dead end.
                raise ValueError(str(data) + " is not in the tree")
            elif np.allclose(data, current.value):
                return current                      # Base case 2: data found!
            elif data[current.pivot] < current.value[current.pivot]:
                return _step(current.left)          # Recursively search left.
            else:
                return _step(current.right)         # Recursively search right.

        # Start the recursive search at the root of the tree.
        return _step(self.root)

    # Problem 3
    def insert(self, data):
        """Insert a new node containing the specified data.

        Parameters:
            data ((k,) ndarray): a k-dimensional point to insert into the tree.

        Raises:
            ValueError: if data does not have the same dimensions as other
                values in the tree.
            ValueError: if data is already in the tree
        """
        if not isinstance(data, np.ndarray): #check for correct input
            raise TypeError("Not a numpy array")
        
        if self.root is None: #check the case where the tree is empty
            self.root = KDTNode(data)
            self.root.pivot = 0
            self.k = len(data)
            return
        
        if len(data) != self.k: #make sure the dimension is correct
            raise ValueError(f"Point needs dim {self.k}")
        
        def i_step(current):#recursively iterate through the tree to find the insertion point
            if np.allclose(data, current.value): #checks if point is already in the tree
                raise ValueError("Point already in tree")
            
            go_left = data[current.pivot] < current.value[current.pivot] #check which direction to go
            if go_left and current.left is None:
                return current, True #insert on left
            elif not go_left and current.right is None:
                return current, False #insert on right
            
            next_node = current.left if go_left else current.right #continue looking
            return i_step(next_node)
        
        new_node = KDTNode(data) #create the new node
        parent, is_left = i_step(self.root) #find the parent and direction
        new_node.pivot = (parent.pivot+1)%self.k #set the pivot

        if is_left: #link the parent to the new node
            parent.left = new_node
        else:
            parent.right = new_node

        

    # Problem 4
    def query(self, z):
        """Find the value in the tree that is nearest to z.

        Parameters:
            z ((k,) ndarray): a k-dimensional target point.

        Returns:
            ((k,) ndarray) the value in the tree that is nearest to z.
            (float) The Euclidean distance from the nearest neighbor to z.
        """
        def KDSearch(current, nearest, d_star):
            if current is None:
                return nearest, d_star
            
            x = current.value #initialize values
            i = current.pivot
            d_xz = np.linalg.norm(x-z)

            if d_xz < d_star: #update nearest neighbor if closer
                nearest, d_star = current, d_xz

            if z[i] < x[i]: #Recursively search the appropriate subtree
                nearest, d_star = KDSearch(current.left, nearest, d_star)
                if z[i] + d_star >= x[i]: #check the other side
                    nearest, d_star = KDSearch(current.right, nearest, d_star)
            else:
                nearest, d_star = KDSearch(current.right, nearest, d_star)
                if z[i] - d_star <= x[i]: #check the other side
                    nearest, d_star = KDSearch(current.left, nearest, d_star)
            return nearest, d_star
        #initial call to KDSearch
        node, d_star = KDSearch(self.root, self.root, np.linalg.norm(self.root.value - z))
        return node.value, d_star

    def __str__(self):
        """String representation: a hierarchical list of nodes and their axes.

        Example:                           'KDT(k=2)
                    [5,5]                   [5 5]   pivot = 0
                    /   \                   [3 2]   pivot = 1
                [3,2]   [8,4]               [8 4]   pivot = 1
                    \       \               [2 6]   pivot = 0
                    [2,6]   [7,5]           [7 5]   pivot = 0'
        """
        if self.root is None:
            return "Empty KDT"
        nodes, strs = [self.root], []
        while nodes:
            current = nodes.pop(0)
            strs.append("{}\tpivot = {}".format(current.value, current.pivot))
            for child in [current.left, current.right]:
                if child:
                    nodes.append(child)
        return "KDT(k={})\n".format(self.k) + "\n".join(strs)


# Problem 5: Write a KNeighborsClassifier class.
class KNeighborsClassifier:
    """A k-nearest neighbors classifier that uses SciPy's KDTree to solve
    the nearest neighbor problem efficiently.
    """
    def __init__(self, n_neighbors):
        self.n_neighbors = n_neighbors
        self.tree = None
        self.labels = None

    def fit(self, X, y):
        self.tree = KDTree(X)
        self.labels = y

    def predict(self, z):
        distances, indices = self.tree.query(z, k=self.n_neighbors)
        neighbor_labels = self.labels[indices]
        most_common_label = stats.mode(neighbor_labels).mode[0]

        return most_common_label


# Problem 6
def prob6(n_neighbors, filename="mnist_subset.npz"):
    """Extract the data from the given file. Load a KNeighborsClassifier with
    the training data and the corresponding labels. Use the classifier to
    predict labels for the test data. Return the classification accuracy, the
    percentage of predictions that match the test labels.

    Parameters:
        n_neighbors (int): the number of neighbors to use for classification.
        filename (str): the name of the data file. Should be an npz file with
            keys 'X_train', 'y_train', 'X_test', and 'y_test'.

    Returns:
        (float): the classification accuracy.
    """
    data = np.load("mnist_subset.npz")
    X_train = data["X_train"].astype(np.float64)
    y_train = data["y_train"]
    X_test = data["X_test"].astype(np.float64)
    y_test = data["y_test"]

    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)

    predictions = np.array([knn.predict(x) for x in X_test])

    accuracy = np.mean(predictions == y_test) * 100

    return accuracy


