"""Unit testing file for the Simplex lab"""

import simplex
import numpy as np

def test_simplex():
    """
    Write at least one unit test for problem 5, the simplex solver.
    """
    c = np.array([-4, -3])
    A = np.array([[2, 1], [1, 2]])
    b = np.array([10, 8])
    # run the solver:
    solver = simplex.SimplexSolver(c, A, b)
    sol = solver.solve()

    # Checks if it returned the correct value
    assert sol[0] == -22, "Incorrect result from the simplex method"


def test_simplex_example():
    # Sets up the values for the simplex problem.
    c = np.array([-3, -2])
    b = np.array([2, 5, 7])
    A = np.array([[1, -1], [3, 1], [4, 3]])

    # Runs the simplex solver.
    solver = simplex.SimplexSolver(c, A, b)
    sol = solver.solve()

    # Checks if it returned the correct value
    assert sol[0] == -5.2, "Incorrect result from the simplex method"
