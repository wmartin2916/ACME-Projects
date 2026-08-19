"""Unit testing file for binary_trees.py"""

import binary_trees
import pytest


@pytest.fixture # pytest fixture to help in the construction of a tree
def build_the_tree():
    tree_1 = binary_trees.BST()
    for i in [4, 3, 8, 1, 2, 9, 23, 6, 5, 7]:
        tree_1.insert(i)
    return tree_1


def test_dll_insert():
    """Unit test problem 1, creating an insert method for your DoublyLinkedList class."""
    list1 = binary_trees.DoublyLinkedList()

    list1.insert(0, 0)
    assert list1.__str__() == '[0]', 'failed to insert in an empty list'

    list1.insert(0, 1)
    assert list1.__str__() == '[1, 0]', 'failed to insert at beginning of list'

    list1.insert(2, 2)
    assert list1.__str__() == '[1, 0, 2]', 'failed to insert at end of list'

    list1.insert(2, 3)
    assert list1.__str__() == '[1, 0, 3, 2]', 'failed to insert in middle of list'

    assert list1.head.value == 1, 'failed to track head attribute'
    assert list1.tail.value == 2, 'failed to track tail attribute'

    with pytest.raises(IndexError):
        list1.insert(5, 4), "Did not raise an index error for trying to insert at an invalid index"


def test_bst_insert(build_the_tree):
    """Unit test problem 3, creating an insert method for your BST class."""

    tree1 = build_the_tree
    assert tree1.root.value == 4, "root inserted incorrectly"

    parent = tree1.root
    assert parent.right.value == 8, "right child of root inserted incorrectly"
    assert parent.left.value == 3, "left child of root inserted incorrectly"

    val1 = parent.left
    assert val1.left.value == 1, "left child with no right child inserted incorrectly"
    assert val1.right is None, "right child of node should be None"

    val2 = parent.right.left
    assert val2.left.value == 5, "left child of node in middle of tree is incorrect"
    assert val2.right.value == 7, "right child of node in middle of tree is incorrect"

    val3 = parent.right.right.right
    assert val3.left is None, "base level of tree should have no left child"
    assert val3.right is None, "base level of tree should have no right child"

    with pytest.raises(ValueError):
        tree1.insert(1), "Did not raise a value error for trying to insert a duplicate node"

    #check if insertion of one node is correct
    tree2 = binary_trees.BST()
    tree2.insert(1)
    val4 = tree2.root

    assert val4.left is None
    assert val4.right is None
    assert val4.prev is None


def test_bst_remove(build_the_tree):
    """Unit test problem 4, testing the remove method for your BST class."""
    
    tree1 = build_the_tree
    
    # Verify initial tree structure
    assert tree1.root.value == 4, "root inserted incorrectly"
    assert tree1.root.left.value == 3, "left child of root inserted incorrectly"
    assert tree1.root.right.value == 8, "right child of root inserted incorrectly"
    
    # Remove a leaf node (2) and check structure
    tree1.remove(2)
    assert tree1.root.left.left.right is None

    # Check that other nodes remain unaffected
    assert tree1.find(1).value == 1, "1 should still be in the tree"
    
    # Remove a node with one child (6)
    tree1.remove(6)
    with pytest.raises(ValueError):
        tree1.find(6), "Did not raise a ValueError for trying to find a removed node (6)"
    assert tree1.find(5).value == 5, "5 should still be in the tree"
    assert tree1.root.right.left == 5
    assert tree1.root.right.left.left is None
    assert tree1.root.right.left.right == 7

    # Remove a node with two children (8)
    tree1.remove(8)
    with pytest.raises(ValueError):
        tree1.find(8), "Did not raise a ValueError for trying to find a removed node (8)"
    assert tree1.find(4).value == 4, "4 should still be in the tree"
    assert tree1.find(9).value == 9, "9 should still be in the tree"


    # Remove the root (4)
    tree1.remove(4)
    with pytest.raises(ValueError):
        tree1.find(4), "Did not raise a ValueError for trying to find a removed root (4)"
    assert tree1.root.value == 3, "New root should be 3 after removing the previous root"

    # Test removing a non-existent node (100)
    with pytest.raises(ValueError):
        tree1.remove(100), "Did not raise a ValueError for trying to remove a non-existent node (100)"

    # Remove all remaining nodes
    tree1.remove(3)
    tree1.remove(1)
    tree1.remove(5)
    tree1.remove(7)
    tree1.remove(9)
    tree1.remove(23)

    # The tree should be empty now
    with pytest.raises(ValueError):
        tree1.remove(2), "Did not raise a ValueError for trying to remove from an empty tree"









