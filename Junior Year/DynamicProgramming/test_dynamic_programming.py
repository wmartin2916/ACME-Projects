"""Unit testing file for the Dynamic Programming lab"""


import dynamic_programming
import numpy as np

def test_eat_cake():
    """
    Create a unit test to test your function from problem 6, your eat_cake function.
    You can do this by making sure the matrices produced for the example match up
    with what is in the pdf for the lab.
    """
    # set test parameters
    T = 3
    N = 10
    B = 0.9
    u = lambda x: np.sqrt(x)
    # call function
    A, P = dynamic_programming.eat_cake(T, N, B, u)
    # check shape
    expected_shape = (N + 1, T + 1)
    assert A.shape == expected_shape, f"Value matrix A shape is {A.shape}; expected {expected_shape}"
    assert P.shape == expected_shape, f"Policy matrix P shape is {P.shape}; expected {expected_shape}"
    # check boundary conditions:
    for i in range(N + 1):
        expected_value = u(i / N)
        expected_policy = i / N
        assert np.allclose(A[i, T], expected_value, rtol=1e-5)
        assert np.allclose(P[i, T], expected_policy, rtol=1e-5)



def test_calc_stopping():
    # Finds the expected value and the stopping index for N = 4.
    expected_val, index = dynamic_programming.calc_stopping(4)

    # Checks to make sure the stopping values are correct.
    assert abs(expected_val - 0.4583) <= 1e-3, "Incorrect expected value"
    assert index == 1, "Incorrect index"
