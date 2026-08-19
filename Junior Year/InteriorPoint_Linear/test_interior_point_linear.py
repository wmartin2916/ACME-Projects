"""Unit testing file for Interior Point (Linear) Lab"""

import numpy as np
from interior_point_linear import randomLP, interiorPoint

def test_interiorPoint():
    """
    Write at least one unit test for your interiorPoint function.
    """
    # define j and k
    j, k = 7, 5
    # run the auxiliary function
    A, b, c, x = randomLP(j, k)
    # run our function
    point, val = interiorPoint(A, b, c)
    # check if the same
    assert np.allclose(x, point[:k])