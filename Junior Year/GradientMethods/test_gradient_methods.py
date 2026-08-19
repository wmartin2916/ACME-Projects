"""Unit testing file for Gradient Descent Methods lab"""

import gradient_methods
import numpy as np

def test_nonlinear_conjugate_gradient():
    """
    Write at least one unit test for problem 3, the nonlinear conjugate gradient function.
    """
    # initialize the values by pulling the rosenbrock function and its derivative
    f, df = gradient_methods.opt.rosen, gradient_methods.opt.rosen_der
    # initialize x array
    x = np.array([10, 10])
    # run the opt,fmin_cg to get Scipy's result
    scipy_result = gradient_methods.opt.fmin_cg(f, np.array([10, 10]), fprime=df)
    # run our function to get our result
    our_result, _, _ = gradient_methods.nonlinear_conjugate_gradient(f, df, x, tol=1e-6, maxiter=500)
    # compare the results and send an error if they aren't within tolerance
    assert np.allclose(scipy_result, our_result), "Incorrect solution for the nonlinear function, it is not within the tolerance."

def test_conjugate_gradient():
    # Tests different sized matrices to see if they converge
    for n in range(1, 5):
        A = np.random.random((n, n))
        b = np.random.random(n)
        Q = A.T @ A
        x, conv, k = gradient_methods.conjugate_gradient(Q, b, np.random.random(n))
        if conv:
            assert np.allclose(Q @ x, b), "Incorrect vector found"