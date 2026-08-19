"""Unit testing file svd_image_compression.py"""


import svd_image_compression as sv
import numpy as np
import numpy.linalg as nla

def test_compact_svd(): # problem 1
        """Unit test for the algorithm to compute the compact SVD of a matrix"""
        m = 7 # change m and n as you see fit
        n = 6
        A = np.random.randint(1, 10, (m, n)).astype(float)
        U, sigma, V =  sv.compact_svd(A) 

        assert np.allclose(U@np.diag(sigma)@V, A) is True, "Incorrect truncated SVD"
        assert np.allclose(U.T @ U, np.identity(n)) is True, "U is not orthonormal"
        assert np.allclose(V.T @ V, np.identity(n)) is True, "V is not orthonormal"
        assert nla.matrix_rank(A) == len(sigma), "Number of nonzero singular values is not equal to rank of A"
        
def test_svd_approx(): # problem 3
    """Unit test for approximating the rank S SVD approximation of a matrix A"""
    A = np.random.random((20,20)) #initialize A and rank
    k = 5

    Ak, storage = sv.svd_approx(A, k) #calculate using the approximation function
    assert np.linalg.matrix_rank(Ak) ==k, "Rank of Ak != k"

    frobenius = np.linalg.norm(A-Ak, 'fro') #check if the frobenius norm is correct
    assert frobenius <= np.linalg.norm(A, 'fro'), "Frobenius norm is incorrect"

    U_k_size = Ak.shape[0]*k #check that the storage is equal to the sum of these elements
    sigma_k_size = k
    Vh_k_size = k * Ak.shape[1]
    expected_storage = U_k_size + sigma_k_size + Vh_k_size
    assert storage == expected_storage, "Storage is not correct"
    #Check that a ValueError is raise for incorrect rank input
    try:
        sv.svd_approx(A, 25)
        assert False, "Expected a ValueError when k>rank(A)"
    except ValueError:
        pass

