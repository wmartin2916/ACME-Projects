"""Unit testing file for CVXPY Intro lab"""


import cvxpy_intro
import numpy as np

def test_prob5():
    """
    Write at least one unit test for problem 5.
    """
    # initialize the matrix
    A = np.array([[1, 2, 0],
                  [0, 1, 1]])
    # initialize the vector
    b = np.array([3, 1])
    # solve
    x_star, val = cvxpy_intro.prob5(A, b)
    # solutions
    exp_x = np.array([0.0, 1.0, 0.0])
    exp_val = 1.0

    assert np.linalg.norm(x_star - exp_x) <= 1e-3, "Returned the wrong minimizer"
    assert abs(val - exp_val) <= 1e-3, "Returned the wrong mimimum"


def test_l1Min():
    # Sets up the matrix and vector
    A = np.array([[1, 2, 1, 1],
                 [0, 3, -2, -1]])
    b = np.array([7, 4])

    # Runs the l1Min function on the matrix and vector
    x, ans = cvxpy_intro.l1Min(A, b)
    
    # Checks for the correct vector and minimum value
    assert np.linalg.norm(x - np.array([0.0, 2.571, 1.857, 0.0])) <= 1e-3, "Returned the wrong minimizer"
    assert abs(ans - 4.429) <= 1e-3, "Returned the wrong mimimum"
