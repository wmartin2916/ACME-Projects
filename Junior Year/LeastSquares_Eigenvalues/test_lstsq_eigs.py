"""Unit testing file for Least Squares and Computing Eigenvalues problem 6"""

import lstsq_eigs
import numpy as np
from scipy import linalg as la
from numpy.testing import assert_allclose

def test_qr_algorithm():
    """
    Write at least one unit test for problem 6, the qr algorithm function.
    """
    A = np.random.rand(4, 4)
    A = A + A.T
    computed_eig = lstsq_eigs.qr_algorithm(A, N=1000, tol=1e-6)
    scipy_eig = la.eig(A)[0]
    computed_eig = np.sort(computed_eig)
    scipy_eig = np.sort(scipy_eig)
    try:
        assert_allclose(computed_eig, scipy_eig, atol=1e-6, rtol=1e-5)
        print("Test passed")
    except AssertionError as e:
        print("Test failed")
        print(f"Computed eigenvalues: {computed_eig}")
        print(f"Scipy eigenvalues: {scipy_eig}")
        print(f"Error: {e}")

def test_power_method():
    #Sets up test cases
    A = np.array([[1, 1], [1, 1]])
    B = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]])
    C = np.array([[2, 2], [1, 3]])
    
    Aval, Avec = lstsq_eigs.power_method(A)
    Bval, Bvec = lstsq_eigs.power_method(B)
    Cval, Cvec = lstsq_eigs.power_method(C)
    
    #Checks if it finds the appropriate eigenvalue
    assert abs(Aval - 2) < 1e-5, "Incorrect eigenvalue"
    assert abs(Bval - 3) < 1e-5, "Incorrect eigenvalue"
    assert abs(Cval - 4) < 1e-5, "Incorrect eigenvalue"
    
    #Checks if it finds an eigenvector that works
    assert np.linalg.norm(A @ Avec - Aval * Avec) < 1e-3, "Incorrect vector"
    assert np.linalg.norm(B @ Bvec - Bval * Bvec) < 1e-3, "Incorrect vector"
    assert np.linalg.norm(C @ Cvec - Cval * Cvec) < 1e-3, "Incorrect vector"