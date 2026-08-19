# oneD_optimization.py
"""Volume 2: One-Dimensional Optimization.
Will Martin
Section 2
2/12/2025
"""

import numpy as np
import scipy
from matplotlib import pyplot as plt

# Problem 1
def newton(f, x0, Df, tol=1e-5, maxiter=15):
    """Use Newton's method to approximate a zero of the function f.

    Parameters:
        f (function): a function from R^n to R^n (assume n=1 until Problem 5).
        x0 (float or ndarray): The initial guess for the zero of f.
        Df (function): The derivative of f, a function from R^n to R^(nxn).
        tol (float): Convergence tolerance. The function should returns when
            the difference between successive approximations is less than tol.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        (float or ndarray): The approximation for a zero of f.
        (bool): Whether or not Newton's method converged.
        (int): The number of iterations computed.
    """
    # iterate through the allowed # of times:
    for i in range(maxiter):
        # set x1 according to newton's method
        x1 = x0 - (f(x0) / Df(x0))
        # check if it converged
        if np.abs(x1 - x0) < tol:
            # return x, convergence, and amount of iterations
            return x1, True, float(i)
        # update x0
        x0 = x1
    # return x0, False convergence, and maxiters if failed to converge
    return x0, False, maxiter
        






# Problem 2
def plot_basins(f, Df, zeros, domain, res=1000, iters=15):
    """Plot the basins of attraction of f on the complex plane.

    Parameters:
        f (function): A function from C to C.
        Df (function): The derivative of f, a function from C to C.
        zeros (ndarray): A 1-D array of the zeros of f.
        domain ([r_min, r_max, i_min, i_max]): A list of scalars that define
            the window limits and grid domain for the plot.
        res (int): A scalar that determines the resolution of the plot.
            The visualized grid has shape (res, res).
        iters (int): The exact number of times to iterate Newton's method.
    """
    # create the grid for the complex plane
    x = np.linspace(domain[0], domain[1], res)
    y = np.linspace(domain[2], domain[3], res)
    X, Y = np.meshgrid(x, y)
    # create the initial guesses
    Z = X + 1j * Y
    # Run Newton's Method:
    for i in range(iters):
        Z = Z - f(Z) / Df(Z)
    zeros = np.array(zeros)
    # find the index closest to zero for all Z values
    d = np.abs(Z[..., np.newaxis] - zeros)
    basins = np.argmin(d, axis=-1)
    # plot the basins
    plt.figure(figsize=(8, 8))
    plt.pcolormesh(X, Y, basins, cmap="brg", shading='auto')
    plt.xlabel('Real Axis')
    plt.ylabel('Imaginary Axis')
    plt.title('Basins')
    plt.show()

# Problem 3
def secant1d(df, x0, x1, tol=1e-5, maxiter=100):
    """Use the secant method to minimize a function f:R->R.

    Parameters:
        df (function): The first derivative of f.
        x0 (float): An initial guess for the minimizer of f.
        x1 (float): Another guess for the minimizer of f.
        tol (float): The stopping tolerance.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        (float): The approximate minimizer of f.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    # iterate through the max iterations:
    for i in range(maxiter):
        # use the secant method
        x2 = (x0 * df(x1) - x1 * df(x0)) / (df(x1) - df(x0))
        # check for convergence and return
        if np.abs(x2 - x1) < tol:
            return x2, True, i
        # update the x values
        x0 = x1
        x1 = x2


# Problem 4
def backtracking(f, Df, x, p, alpha=1, rho=.9, c=1e-4):
    """Implement the backtracking line search to find a step size that
    satisfies the Armijo condition.

    Parameters:
        f (function): A function f:R^n->R.
        Df (function): The first derivative (gradient) of f.
        x (float): The current approximation to the minimizer.
        p (float): The current search direction.
        alpha (float): A large initial step length.
        rho (float): Parameter in (0, 1).
        c (float): Parameter in (0, 1).

    Returns:
        alpha (float): Optimal step size.
    """
    # follow the backtracking algortihm given in the lab
    Dfp = Df(x) @ p
    # set f(x)
    f_x = f(x)
    # run a while loop to update alpha
    while (f(x + alpha * p) > (f_x + c*alpha*Dfp)):
        alpha = rho * alpha
    # return alpha
    return alpha

def test2():
    # test the basin plots
    f1 = lambda x: x**3 - 1
    df = lambda x: 3 * x**2
    zeros1 = [1, -0.5 + np.sqrt(3)/2*1j, -0.5 - np.sqrt(3)/2*1j]
    domain1 = [-1.5, 1.5, -1.5, 1.5]
    res1 = 500
    iters1 = 30
    plot_basins(f1, df, zeros1, domain1, res1, iters1)

def testsec():
    # test the function against the scipy optimizer
    df = lambda x: 2*x + np.cos(x) + 10*np.cos(10*x)
    min = secant1d(df, 0, -1, tol=1e-10, maxiter=500)[0]
    print(min)
    opt = scipy.optimize.newton(df, x0=0, tol=1e-10, maxiter=500)
    print(opt)
    # plot the function
    domain = np.linspace(-3, 3, 500)
    plt.plot(domain, df(domain))
    plt.plot(min, df(min), 'b.')
    plt.show()


if __name__ == "__main__":
    # test2()
    testsec()
