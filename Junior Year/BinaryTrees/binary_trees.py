# binary_trees.py
"""Volume 2: Binary Trees.
Will Martin
Section 2
10/21/24
"""

# These imports are used in BST.draw().
import numpy as np
from time import time
from matplotlib import pyplot as plt

import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout


class DoublyLinkedListNode:
    """A node with a value and references to the previous and next nodes."""
    def __init__(self, data):
        self.value = data
        self.prev, self.next = None, None

class DoublyLinkedList:
    """A doubly linked list with a head and a tail."""
    def __init__(self):
        self.head, self.tail = None, None
        self.size = len(self)

    def __len__(self):
        '''Return the number of nodes in the list.'''
        count = 0
        current = self.head
        while current:
            count += 1
            current = current.next
        return count

    def __str__(self):
        '''Format and return the list like a standard Python list.'''
        result = []
        current = self.head
        while current:
            result.append(str(current.value))
            current = current.next
        return '[' + ', '.join(result) + ']'

    # Problem 1
    def insert(self, index, data):
        '''Insert a piece of data as a new node before the given
        index so that the new node is now at index.
        '''
        if index<0 or index>len(self):
            raise IndexError("invalid index") #check for a valid index
        new_node = DoublyLinkedListNode(data) #create the node using the class
        if self.head is None: #insert into an empty list
            self.head = self.tail = new_node
        elif index == 0: #insert at head
            new_node.next = self.head
            self.head.prev = new_node
            self.head = new_node
            return
        elif index == len(self): #insert at tail
            new_node.prev = self.tail
            self.tail.next = new_node
            self.tail = new_node
        else: #insert anywhere else
            current = self.head
            for i in range(index):
                current = current.next
            new_node.prev = current.prev
            new_node.next = current
            current.prev.next = new_node
            current.prev = new_node
        self.size += 1 #update the list size

    def iterative_find(self, data):
        """Search iteratively for a node containing the data.
        If there is no such node in the list, including if the list is empty,
        raise a ValueError.

        Returns:
            (DoublyLinkedListNode): the node containing the data.
        """
        current = self.head
        while current is not None:
            if current.value == data:
                return current
            current = current.next
        raise ValueError(str(data) + " is not in the list")

    # Problem 2
    def recursive_find(self, data):
        """Search recursively for the node containing the data.
        If there is no such node in the list, including if the list is empty,
        raise a ValueError.

        Returns:
            (DoublyLinkedListNode): the node containing the data.
        """
        def _recursive_find(node):
            if node is None: #base case if node is none
                raise ValueError(str(data) + " is not in the list")
            if node.data == data: #base case if node contains data
                return node
            return _recursive_find(node.next)
        #run the recursive search
        return _recursive_find(self.head)


class BSTNode:
    """A node class for binary search trees. Contains a value, a
    reference to the parent node, and references to two child nodes.
    """
    def __init__(self, data):
        """Construct a new node and set the value attribute. The other
        attributes will be set when the node is added to a tree.
        """
        self.value = data
        self.prev = None        # A reference to this node's parent node.
        self.left = None        # self.left.value < self.value
        self.right = None       # self.value < self.right.value


class BST:
    """Binary search tree data structure class.
    The root attribute references the first node in the tree.
    """
    def __init__(self):
        """Initialize the root attribute."""
        self.root = None

    def find(self, data):
        """Return the node containing the data. If there is no such node
        in the tree, including if the tree is empty, raise a ValueError.
        """

        # Define a recursive function to traverse the tree.
        def _step(current):
            """Recursively step through the tree until the node containing
            the data is found. If there is no such node, raise a Value Error.
            """
            if current is None:                     # Base case 1: dead end.
                raise ValueError(str(data) + " is not in the tree.")
            if data == current.value:               # Base case 2: data found!
                return current
            if data < current.value:                # Recursively search left.
                return _step(current.left)
            else:                                   # Recursively search right.
                return _step(current.right)

        # Start the recursion on the root of the tree.
        return _step(self.root)

    # Problem 3
    def insert(self, data):
        """Insert a new node containing the specified data.

        Raises:
            ValueError: if the data is already in the tree.

        Example:
            >>> tree = BST()                    |
            >>> for i in [4, 3, 6, 5, 7, 8, 1]: |            (4)
            ...     tree.insert(i)              |            / \
            ...                                 |          (3) (6)
            >>> print(tree)                     |          /   / \
            [4]                                 |        (1) (5) (7)
            [3, 6]                              |                  \
            [1, 5, 7]                           |                  (8)
            [8]                                 |
        """
        def _step(current):
            if data == current.value:
                raise ValueError(f"{data} already exists")
            elif data < current.value:
                if current.left is None:
                    current.left = BSTNode(data)
                else:
                    _step(current.left)
            else:
                if current.right is None:
                    current.right = BSTNode(data)
                else:
                    _step(current.right)
        if self.root is None:
            self.root = BSTNode(data)
        else:
            _step(self.root)


    # Problem 4
    def remove(self, data):
        """Remove the node containing the specified data.

        Raises:
            ValueError: if there is no node containing the data, including if
                the tree is empty.

        Examples:
            >>> print(12)                       | >>> print(t3)
            [6]                                 | [5]
            [4, 8]                              | [3, 6]
            [1, 5, 7, 10]                       | [1, 4, 7]
            [3, 9]                              | [8]
            >>> for x in [7, 10, 1, 4, 3]:      | >>> for x in [8, 6, 3, 5]:
            ...     t1.remove(x)                | ...     t3.remove(x)
            ...                                 | ...
            >>> print(t1)                       | >>> print(t3)
            [6]                                 | [4]
            [5, 8]                              | [1, 7]
            [9]                                 |
                                                | >>> print(t4)
            >>> print(t2)                       | [5]
            [2]                                 | >>> t4.remove(1)
            [1, 3]                              | ValueError: <message>
            >>> for x in [2, 1, 3]:             | >>> t4.remove(5)
            ...     t2.remove(x)                | >>> print(t4)
            ...                                 | []
            >>> print(t2)                       | >>> t4.remove(5)
            []                                  | ValueError: <message>
        """
        if self.root is None:
            raise ValueError(f"{data} isn't valid")
        self.root = self._remove(self.root, data)
    
    def _remove(self, node, data):
        if node is None:
            raise ValueError(f"{data} isn't valid")
        
        if data < node.value:
            node.left = self._remove(node.left, data)
        elif data > node.value:
            node.right = self._remove(node.right, data)
        else:
            if node.left is None and node.right is None:
                return None
            
            if node.left and node.right:
                predecessor = node.left
                while predecessor.right:
                    predecessor = predecessor.right
                node.value = predecessor.value
                node.left = self._remove(node.left, predecessor.value)

            else:
                return node.left if node.left else node.right
        return node



    def __str__(self):
        """String representation: a hierarchical view of the BST.

        Example:  (3)
                  / \     '[3]          The nodes of the BST are printed
                (2) (5)    [2, 5]       by depth levels. Edges and empty
                /   / \    [1, 4, 6]'   nodes are not printed.
              (1) (4) (6)
        """
        if self.root is None:                       # Empty tree
            return "[]"
        out, current_level = [], [self.root]        # Nonempty tree
        while current_level:
            next_level, values = [], []
            for node in current_level:
                values.append(node.value)
                for child in [node.left, node.right]:
                    if child is not None:
                        next_level.append(child)
            out.append(values)
            current_level = next_level
        return "\n".join([str(x) for x in out])

    def draw(self):
        """Use NetworkX and Matplotlib to visualize the tree."""
        if self.root is None:
            return

        # Build the directed graph.
        G = nx.DiGraph()
        G.add_node(self.root.value)
        nodes = [self.root]
        while nodes:
            current = nodes.pop(0)
            for child in [current.left, current.right]:
                if child is not None:
                    G.add_edge(current.value, child.value)
                    nodes.append(child)

        # Plot the graph. This requires graphviz_layout (pygraphviz).
        nx.draw(G, pos=graphviz_layout(G, prog="dot"), arrows=True,
                with_labels=True, node_color="C1", font_size=8)
        plt.show()


class AVL(BST):
    """Adelson-Velsky Landis binary search tree data structure class.
    Rebalances after insertion when needed.
    """
    def insert(self, data):
        """Insert a node containing the data into the tree, then rebalance."""
        BST.insert(self, data)      # Insert the data like usual.
        n = self.find(data)
        while n:                    # Rebalance from the bottom up.
            n = self._rebalance(n).prev

    def remove(*args, **kwargs):
        """Disable remove() to keep the tree in balance."""
        raise NotImplementedError("remove() is disabled for this class")

    def _rebalance(self, n):
        """Rebalance the subtree starting at the specified node."""
        balance = AVL._balance_factor(n)
        if balance == -2:                                   # Left heavy
            if AVL._height(n.left.left) > AVL._height(n.left.right):
                n = self._rotate_left_left(n)                   # Left Left
            else:
                n = self._rotate_left_right(n)                  # Left Right
        elif balance == 2:                                  # Right heavy
            if AVL._height(n.right.right) > AVL._height(n.right.left):
                n = self._rotate_right_right(n)                 # Right Right
            else:
                n = self._rotate_right_left(n)                  # Right Left
        return n

    @staticmethod
    def _height(current):
        """Calculate the height of a given node by descending recursively until
        there are no further child nodes. Return the number of children in the
        longest chain down.
                                    node | height
        Example:  (c)                  a | 0
                  / \                  b | 1
                (b) (f)                c | 3
                /   / \                d | 1
              (a) (d) (g)              e | 0
                    \                  f | 2
                    (e)                g | 0
        """
        if current is None:     # Base case: the end of a branch.
            return -1           # Otherwise, descend down both branches.
        return 1 + max(AVL._height(current.right), AVL._height(current.left))

    @staticmethod
    def _balance_factor(n):
        return AVL._height(n.right) - AVL._height(n.left)

    def _rotate_left_left(self, n):
        temp = n.left
        n.left = temp.right
        if temp.right:
            temp.right.prev = n
        temp.right = n
        temp.prev = n.prev
        n.prev = temp
        if temp.prev:
            if temp.prev.value > temp.value:
                temp.prev.left = temp
            else:
                temp.prev.right = temp
        if n is self.root:
            self.root = temp
        return temp

    def _rotate_right_right(self, n):
        temp = n.right
        n.right = temp.left
        if temp.left:
            temp.left.prev = n
        temp.left = n
        temp.prev = n.prev
        n.prev = temp
        if temp.prev:
            if temp.prev.value > temp.value:
                temp.prev.left = temp
            else:
                temp.prev.right = temp
        if n is self.root:
            self.root = temp
        return temp

    def _rotate_left_right(self, n):
        temp1 = n.left
        temp2 = temp1.right
        temp1.right = temp2.left
        if temp2.left:
            temp2.left.prev = temp1
        temp2.prev = n
        temp2.left = temp1
        temp1.prev = temp2
        n.left = temp2
        return self._rotate_left_left(n)

    def _rotate_right_left(self, n):
        temp1 = n.right
        temp2 = temp1.left
        temp1.left = temp2.right
        if temp2.right:
            temp2.right.prev = temp1
        temp2.prev = n
        temp2.right = temp1
        temp1.prev = temp2
        n.right = temp2
        return self._rotate_right_right(n)


# Problem 5
def prob5():
    """Compare the build and search times of the DoublyLinkedList, BST, and
    AVL classes. For search times, use DoublyLinkedList.iterative_find(),
    BST.find(), and AVL.find() to search for 5 random elements in each
    structure. Plot the number of elements in the structure versus the build
    and search times. Use log scales where appropriate.
    """

# Assume the following classes are already defined from previous problems
# DoublyLinkedList, BST, AVL (provided in Additional Materials)

def load_data(file_path):
    """Load the contents of a file into a list."""
    with open(file_path, 'r') as file:
        data = file.read().splitlines()  # Each line is an item
    return data

def time_build(structure, data, name="Structure"):
    """Time the building process of a data structure."""
    start_time = time.time()
    for item in data:
        structure.insert(item)
    end_time = time.time()
    return end_time - start_time

def time_search(structure, items_to_search, search_fn):
    """Time the searching process of a data structure."""
    start_time = time.time()
    for item in items_to_search:
        search_fn(item)
    end_time = time.time()
    return end_time - start_time

def run_experiment(data):
    """Run the full experiment and collect build/search times."""
    n_values = [2**i for i in range(3, 11)]  # 23, 24, ..., 210
    build_times_dll = []
    build_times_bst = []
    build_times_avl = []
    search_times_dll = []
    search_times_bst = []
    search_times_avl = []
    
    for n in n_values:
        subset = random.sample(data, n)
        search_items = random.sample(subset, 5)
        
        # Build the DoublyLinkedList
        dll = DoublyLinkedList()
        bst = BST()
        avl = AVL()
        
        build_times_dll.append(time_build(dll, subset, name="DoublyLinkedList"))
        build_times_bst.append(time_build(bst, subset, name="BST"))
        build_times_avl.append(time_build(avl, subset, name="AVL"))
        
        # Measure search times
        search_times_dll.append(time_search(dll, search_items, dll.iterative_find))
        search_times_bst.append(time_search(bst, search_items, bst.find))
        search_times_avl.append(time_search(avl, search_items, avl.find))
    
    return (n_values, build_times_dll, build_times_bst, build_times_avl,
            search_times_dll, search_times_bst, search_times_avl)

def plot_results(n_values, build_times_dll, build_times_bst, build_times_avl,
                 search_times_dll, search_times_bst, search_times_avl):
    """Plot the results of the experiment."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot build times
    ax1.plot(n_values, build_times_dll, label="DoublyLinkedList", marker='o')
    ax1.plot(n_values, build_times_bst, label="BST", marker='o')
    ax1.plot(n_values, build_times_avl, label="AVL", marker='o')
    ax1.set_title("Build Times")
    ax1.set_xlabel("Number of items (n)")
    ax1.set_ylabel("Time (seconds)")
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend()

    # Plot search times
    ax2.plot(n_values, search_times_dll, label="DoublyLinkedList", marker='o')
    ax2.plot(n_values, search_times_bst, label="BST", marker='o')
    ax2.plot(n_values, search_times_avl, label="AVL", marker='o')
    ax2.set_title("Search Times")
    ax2.set_xlabel("Number of items (n)")
    ax2.set_ylabel("Time (seconds)")
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

