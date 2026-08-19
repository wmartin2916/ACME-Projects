"""Unit testing file for Image Segmentation"""

import image_segmentation
import pytest
import numpy as np
from scipy import sparse as sp

@pytest.fixture
def set_up_matrices():
    # Sets up test cases
    A = np.array([[0, 1, 0, 0, 1, 1],
                  [1, 0, 1, 0, 1, 0],
                  [0, 1, 0, 1, 0, 0],
                  [0, 0, 1, 0, 1, 1],
                  [1, 1, 0, 1, 0, 0],
                  [1, 0, 0, 1, 0, 0]], dtype=float)

    B = np.array([[0, 3, 0, 0, 0, 0],
                  [3, 0, 0, 0, 0, 0],
                  [0, 0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 2, .5],
                  [0, 0, 0, 2, 0, 1],
                  [0, 0, 0, .5, 1, 0]], dtype=float)

    C = np.array([[0, 4, 2, 100],
                  [4, 0, 23, 54],
                  [2, 23, 0, 23],
                  [100, 54, 23, 0]], dtype=float)

    return A, B, C


def test_laplacian(set_up_matrices):
    A, B, C = set_up_matrices

    # Checks for the correct laplacian
    assert (image_segmentation.laplacian(A) == sp.csgraph.laplacian(A)).all(), "Incorrect Laplacian"
    assert (image_segmentation.laplacian(B) == sp.csgraph.laplacian(B)).all(), "Incorrect Laplacian"
    assert (image_segmentation.laplacian(C) == sp.csgraph.laplacian(C)).all(), "Incorrect Laplacian"


def test_connectivity(set_up_matrices):
    """
    Write at least one unit test for the connectivity function.
    """
    A, B, C = set_up_matrices
    total1, algebraic_connectivity1 = image_segmentation.connectivity(A)
    total2, algebraic_connectivity2 = image_segmentation.connectivity(B)
    total3, algebraic_connectivity3 = image_segmentation.connectivity(C)
    assert total1 == 1, "Incorrect components"
    assert np.isclose(algebraic_connectivity1, 1.5858 , atol=1e-8)
    assert total2 == 2, "Incorrect components"
    assert np.isclose(algebraic_connectivity2, 1.0000 , atol=1e-8)
    assert total3 == 1, "Incorrect components"
    assert np.isclose(algebraic_connectivity3, 56.6857 , atol=1e-8)


