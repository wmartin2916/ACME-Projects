# interior_point_linear.py
"""Volume 2: Interior Point for Linear Programs.
Will Martin
Section 2
4/3/2025
"""

import numpy as np
from scipy import linalg as la
from scipy.stats import linregress
from matplotlib import pyplot as plt


# Auxiliary Functions ---------------------------------------------------------
def starting_point(A, b, c):
    """Calculate an initial guess to the solution of the linear program
    min c^T x, Ax = b, x>=0.
    Reference: Nocedal and Wright, p. 410.
    """
    # Calculate x, lam, mu of minimal norm satisfying both
    # the primal and dual constraints.
    B = la.inv(A @ A.T)
    x = A.T @ B @ b
    lam = B @ A @ c
    mu = c - (A.T @ lam)

    # Perturb x and s so they are nonnegative.
    dx = max((-3./2)*x.min(), 0)
    dmu = max((-3./2)*mu.min(), 0)
    x += dx*np.ones_like(x)
    mu += dmu*np.ones_like(mu)

    # Perturb x and mu so they are not too small and not too dissimilar.
    dx = .5*(x*mu).sum()/mu.sum()
    dmu = .5*(x*mu).sum()/x.sum()
    x += dx*np.ones_like(x)
    mu += dmu*np.ones_like(mu)

    return x, lam, mu

# Use this linear program generator to test your interior point method.
def randomLP(j, k):
    """Generate a linear program min c^T x s.t. Ax = b, x>=0.
    First generate m feasible constraints, then add
    slack variables to convert it into the above form.
    Parameters:
        j (int >= k): number of desired constraints.
        k (int): dimension of space in which to optimize.
    Returns:
        A ((j, j+k) ndarray): Constraint matrix.
        b ((j,) ndarray): Constraint vector.
        c ((j+k,), ndarray): Objective function with j trailing 0s.
        x ((k,) ndarray): The first 'k' terms of the solution to the LP.
    """
    A = np.random.random((j, k))*20 - 10
    A[A[:, -1] < 0] *= -1
    x = np.random.random(k)*10
    b = np.zeros(j)
    b[:k] = A[:k, :] @ x
    b[k:] = A[k:, :] @ x + np.random.random(j-k)*10
    c = np.zeros(j+k)
    c[:k] = A[:k, :].sum(axis=0)/k
    A = np.hstack((A, np.eye(j)))
    return A, b, -c, x


# Problems --------------------------------------------------------------------
def interiorPoint(A, b, c, niter=20, tol=1e-16, verbose=False):
    """Solve the linear program min c^T x, Ax = b, x>=0
    using an Interior Point method.

    Parameters:
        A ((m,n) ndarray): Equality constraint matrix with full row rank.
        b ((m, ) ndarray): Equality constraint vector.
        c ((n, ) ndarray): Linear objective function coefficients.
        niter (int > 0): The maximum number of iterations to execute.
        tol (float > 0): The convergence tolerance.

    Returns:
        x ((n, ) ndarray): The optimal point.
        val (float): The minimum value of the objective function.
    """
    # get the shape of A
    m, n = A.shape
    # define the vector values function F
    F = lambda x, lam, mu: np.concatenate((A.T @ lam + mu - c, A @ x - b, np.diag(mu) @ x))

    # find the top 2 rows of the DF
    two_rows = np.vstack((np.hstack((np.zeros((n, n)), A.T, np.eye(n))), np.hstack((A, np.zeros((m, m)), np.zeros((m, n))))))
    # define the function that finds direction
    def find_d(x, lam, mu):
        # create DF using the top two rows
        DF = np.vstack((two_rows, np.hstack((np.diag(mu), np.zeros((n, m)), np.diag(x)))))
        # call our function for F
        f = F(x, lam, mu)
        # set up the system and solve
        solved = la.lu_solve(la.lu_factor(DF), -f + np.insert((np.dot(x, mu) / (10*n))*np.ones(n), 0, np.zeros(n+m)))
        return solved
    
    # write a function that computes the step size
    def step_size(x, mu, delta_x, delta_mu):
        # find the delta_mus < 0:
        mu_neg = delta_mu < 0
        # mind the maximum step size
        alpha_max = np.min((1, np.min(-mu[mu_neg] / delta_mu[mu_neg])))
        # do the same thing for x:
        x_neg = delta_x < 0
        delta_max = np.min((1, np.min(-x[x_neg] / delta_x[x_neg])))
        # step lengths:
        return np.min((1, .95*alpha_max)), np.min((1, .95*delta_max))
    
    # call the auxiliary function to find a starting point
    x, lam, mu = starting_point(A, b, c)
    # iterate through niter times
    for i in range(niter):
        # end the loop if duality < tolerance
        if x @ mu / n < tol:
            break
        # call our function to find direction
        direction = find_d(x, lam, mu)
        # pull the variables
        delta_x = direction[:n]
        delta_lam = direction[n:n+m]
        delta_mu = direction[n+m:]
        # call our function to find the step size
        alpha, delta = step_size(x, mu, delta_x, delta_mu)
        # add to the points in the iteration
        x += delta * delta_x
        lam += alpha * delta_lam
        mu += alpha * delta_mu
    # return the optimal point and minimal value
    return x, c @ x


def leastAbsoluteDeviations(filename='simdata.txt'):
    """Generate and show the plot requested in the lab."""
    # read in the data
    data = np.loadtxt(filename)
    # set the variables using the data and the given code
    m = data.shape[0]
    n = data.shape[1] - 1
    c = np.zeros(3*m + 2*(n + 1))
    c[:m] = 1
    y = np.empty(2*m)
    y[::2] = -data[:, 0]
    y[1::2] = data[:, 0]
    x = data[:, 1:]
    # initialize A using the given code:
    A = np.ones((2*m, 3*m + 2*(n + 1))) 
    A[::2, :m] = np.eye(m)
    A[1::2, :m] = np.eye(m)
    A[::2, m:m+n] = -x
    A[1::2, m:m+n] = x
    A[::2, m+n:m+2*n] = x
    A[1::2, m+n:m+2*n] = -x
    A[::2, m+2*n] = -1
    A[1::2, m+2*n+1] = -1
    A[:, m+2*n+2:] = -np.eye(2*m, 2*m)
    # Call the function
    solution = interiorPoint(A, y, c, niter=10)[0]
    # find the values for beta
    beta = solution[m:m+n] - solution[m+n:m+2*n]
    # find b
    b = solution[m+2*n] - solution[m+2*n+1]
    # use the given code to run a linear regression and plot
    slope, intercept = linregress(data[:, 1], data[:, 0])[:2]
    domain = np.linspace(0, 10, 200)
    # create a scatterplot
    plt.scatter(data[:, 1], data[:, 0])
    plt.plot(domain, beta*domain + b, label="LAD")
    plt.plot(domain, domain*slope + intercept, label="least squares")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    leastAbsoluteDeviations()