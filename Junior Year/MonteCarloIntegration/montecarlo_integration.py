# montecarlo_integration.py
"""Volume 1: Monte Carlo Integration.
Will Martin
Section 2
2/25/2025
"""

import numpy as np
from scipy import stats
from matplotlib import pyplot as plt
from scipy import linalg as la


# Problem 1
def ball_volume(n, N=10000):
    """Estimate the volume of the n-dimensional unit ball.

    Parameters:
        n (int): The dimension of the ball. n=2 corresponds to the unit circle,
            n=3 corresponds to the unit sphere, and so on.
        N (int): The number of random points to sample.

    Returns:
        (float): An estimate for the volume of the n-dimensional unit ball.
    """
    # Random uniform sample from the domain
    x = np.random.uniform(-1, 1, (n, N))
    # take the norms to find the distance from the origin
    norms = la.norm(x, axis=0)
    # check which points are within the unit ball
    inside = np.count_nonzero(norms < 1)
    # calculate the volume estimate of the unit ball
    volume = 2**n * (inside / N)
    return volume



# Problem 2
def mc_integrate1d(f, a, b, N=10000):
    """Approximate the integral of f on the interval [a,b].

    Parameters:
        f (function): the function to integrate. Accepts and returns scalars.
        a (float): the lower bound of interval of integration.
        b (float): the lower bound of interval of integration.
        N (int): The number of random points to sample.

    Returns:
        (float): An approximation of the integral of f over [a,b].

    Example:
        >>> f = lambda x: x**2
        >>> mc_integrate1d(f, -4, 2)    # Integrate from -4 to 2.
        23.734810301138324              # The true value is 24.
    """
    # randomly draw uniform samples from the domain
    x = np.random.uniform(a, b, N)
    # evaluate the function at the x values
    y = f(x)
    # sum the values
    sum_y = np.sum(y)
    # monte carlo estimate:
    montecarlo = (b - a) * sum_y * (1 / N)
    return montecarlo


# Problem 3
def mc_integrate(f, mins, maxs, N=10000):
    """Approximate the integral of f over the box defined by mins and maxs.

    Parameters:
        f (function): The function to integrate. Accepts and returns
            1-D NumPy arrays of length n.
        mins (list): the lower bounds of integration.
        maxs (list): the upper bounds of integration.
        N (int): The number of random points to sample.

    Returns:
        (float): An approximation of the integral of f over the domain.

    Example:
        # Define f(x,y) = 3x - 4y + y^2. Inputs are grouped into an array.
        >>> f = lambda x: 3*x[0] - 4*x[1] + x[1]**2

        # Integrate over the box [1,3]x[-2,1].
        >>> mc_integrate(f, [1, -2], [3, 1])
        53.562651072181225              # The true value is 54.
    """
    # convert mins and maxs to arrays
    mins = np.array(mins)
    maxs = np.array(maxs)
    # find the dimension
    n = len(mins)
    # random draw from uniform distribution
    pts = np.random.uniform(0, 1, (n, N))
    # evaluate the x values using the given formula
    pts = pts.T * (maxs - mins) + mins
    # find the volume:
    volume = np.prod(maxs - mins)
    # find the values of the function for the domain
    vals = [f(sample) for sample in pts]
    # montecarlo:
    montecarlo = volume * (1 / N) * np.sum(vals)
    return montecarlo


# Problem 4
def prob4():
    """Let n=4 and Omega = [-3/2,3/4]x[0,1]x[0,1/2]x[0,1].
    - Define the joint distribution f of n standard normal random variables.
    - Use SciPy to integrate f over Omega.
    - Get 20 integer values of N that are roughly logarithmically spaced from
        10**1 to 10**5. For each value of N, use mc_integrate() to compute
        estimates of the integral of f over Omega with N samples. Compute the
        relative error of estimate.
    - Plot the relative error against the sample size N on a log-log scale.
        Also plot the line 1 / sqrt(N) for comparison.
    """
    # define the mins and maxs for Omega
    mins = [-3/2, 0, 0, 0]
    maxs = [3/4, 1, 1/2, 1]
    # initialize an error list
    errors = []
    # define f as given by the lab file
    f = lambda x: (1 / ((2*np.pi)**(2))) * np.exp(-1 * (x @ x) / 2)
    # initialize matrices for the means and covariance
    means, cov = np.zeros(4), np.eye(4)
    # calculate the actual integral using scipy
    act_int = stats.multivariate_normal.cdf(maxs, lower_limit=mins, mean=means, cov=cov)
    # find the n samples
    ns = np.logspace(1, 5, 20)
    #iterate through the logspace
    for n in ns:
        # estimate the integral with our function
        est_int = mc_integrate(f, mins, maxs, int(n))
        # append the errors to the list
        errors.append(np.abs(act_int - est_int) / np.abs(act_int))
    # plot on a log scale
    plt.loglog(ns, errors, base=10, label="Relative Error")
    plt.loglog(ns, 1/np.sqrt(ns), base=10, label="1/sqrt(N)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    # print(ball_volume(2,10000))
    # print(ball_volume(8,10000))
    # print(mc_integrate1d(lambda x: x**2, -4, 2))
    # print(mc_integrate1d(lambda x: np.sin(x), -2*np.pi, 2*np.pi))
    # print(mc_integrate(lambda x: 3*x[0] - 4*x[1] + x[1]**2, [1, -2], [3, 1]))
    prob4()