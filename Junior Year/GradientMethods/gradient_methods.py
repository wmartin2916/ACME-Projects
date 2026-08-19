# gradient_methods.py
"""Volume 2: Gradient Descent Methods.
Will Martin
Section 2
2/19/2025
"""

import numpy as np
from scipy import linalg as la
from scipy import optimize as opt
from matplotlib import pyplot as plt

# Problem 1
def steepest_descent(f, Df, x0, tol=1e-5, maxiter=100):
    """Compute the minimizer of f using the exact method of steepest descent.

    Parameters:
        f (function): The objective function. Accepts a NumPy array of shape
            (n,) and returns a float.
        Df (function): The first derivative of f. Accepts and returns a NumPy
            array of shape (n,).
        x0 ((n,) ndarray): The initial guess.
        tol (float): The stopping tolerance.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        ((n,) ndarray): The approximate minimum of f.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    # define the function that find ak
    ak = lambda a: f(x0 - a*Df(x0).T)
    # iterate through the given # of iterations:
    for i in range(maxiter):
        # set a0 to the argmin of ak
        a0 = opt.minimize_scalar(ak).x
        # compute x1 using exact gradient descent
        x1 = x0 - (a0 * Df(x0).T)
        # check if it is within tolerance:
        if np.max(np.abs(Df(x0))) < tol:
            return x1, True, i
        # update x0
        x0 = x1
    # return if not converged in given time
    return x0, False, maxiter
    


# Problem 2
def conjugate_gradient(Q, b, x0, tol=1e-4):
    """Solve the linear system Qx = b with the conjugate gradient algorithm.

    Parameters:
        Q ((n,n) ndarray): A positive-definite square matrix.
        b ((n, ) ndarray): The right-hand side of the linear system.
        x0 ((n,) ndarray): An initial guess for the solution to Qx = b.
        tol (float): The convergence tolerance.

    Returns:
        ((n,) ndarray): The solution to the linear system Qx = b.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    # find the dimension
    n = len(x0)
    # calculate r0 and d0
    r0 = Q @ x0 - b
    d0 = -r0
    # initialize k
    k = 0
    # run conjugate gradient descent until within tolerance
    while la.norm(r0) >= tol:
        if k == n: return x0, False, k
        # follow the pseudo code algorithm to update terms
        ak = (r0 @ r0) / (d0.T @ Q @ d0)
        x1 = x0 + ak * d0
        r1 = r0 + ak * Q @ d0
        b1 = (r1 @ r1) / (r0 @ r0)
        d1 = -r1 + b1 * d0
        # update the terms
        x0 = x1
        r0 = r1
        d0 = d1
        k += 1
    #if iterations are less than dimension of Q we converged
    if k <= n:
        return x1, True, k



# Problem 3
def nonlinear_conjugate_gradient(f, df, x0, tol=1e-5, maxiter=100):
    """Compute the minimizer of f using the nonlinear conjugate gradient
    algorithm.

    Parameters:
        f (function): The objective function. Accepts a NumPy array of shape
            (n,) and returns a float.
        Df (function): The first derivative of f. Accepts and returns a NumPy
            array of shape (n,).
        x0 ((n,) ndarray): The initial guess.
        tol (float): The stopping tolerance.
        maxiter (int): The maximum number of iterations to compute.

    Returns:
        ((n,) ndarray): The approximate minimum of f.
        (bool): Whether or not the algorithm converged.
        (int): The number of iterations computed.
    """
    # complete the first iteration before looping:
    x1 = x0
    r0 = -df(x0).T
    d1 = r0
    # define the function for the alphas
    ak = lambda a: f(x1 + a*d1)
    a0 = opt.minimize_scalar(ak).x
    x1 = x1 + a0*d1
    k=1
    # now, loop through to complete the other iterations
    while la.norm(r0) >= tol and k < maxiter:
        #follow the pseudocode for nonlinear conjugate gradient descent:
        r1 = -df(x1).T
        b1 = (r1 @ r1) / (r0 @ r0)
        d1 = r1 + b1*d1
        a1 = opt.minimize_scalar(ak).x
        # update the terms
        x1 = x1 + a1 * d1
        k += 1
        r0 = r1
    # check for convergence and return the respective outcome
    if k <= maxiter:
        return x1, True, k
    else:
        return x0, False, maxiter




# Problem 4
def prob4(filename="linregression.txt",
          x0=np.array([-3482258, 15, 0, -2, -1, 0, 1829])):
    """Use conjugate_gradient() to solve the linear regression problem with
    the data from the given file, the given initial guess, and the default
    tolerance. Return the solution to the corresponding Normal Equations.
    """
    # load in the data from linregression.txt
    data = np.loadtxt(filename)
    # find the dimensions of the data
    nr, nc = np.shape(data)
    # Create the least squares matrix A
    A = np.hstack((np.ones(nr).reshape(-1, 1), data[:, 1:]))
    f = data[:, 0]
    # find Q and b which are needed for the least squares
    Q = A.T @ A #symmetric matrix Q
    b = A.T @ f
    # run the conjugate_gradient function
    return conjugate_gradient(Q, b, x0)[0]

# Problem 5
class LogisticRegression1D:
    """Binary logistic regression classifier for one-dimensional data."""

    def fit(self, x, y, guess):
        """Choose the optimal beta values by minimizing the negative log
        likelihood function, given data and outcome labels.

        Parameters:
            x ((n,) ndarray): An array of n predictor variables.
            y ((n,) ndarray): An array of n outcome variables.
            guess (array): Initial guess for beta.
        """
        # find m
        m = len(x)
        # negative log function based on the formula in the lab text
        log = lambda b: np.sum([np.log(1 + np.exp(-(b[0] + b[1]*x[i]))) + (1 - y[i])*(b[0] + b[1]*x[i]) for i in range(m)])
        # minimize the log function
        min = opt.fmin_cg(log, guess, disp=False)
        # save as attributes
        self.b0 = min[0]
        self.b1 = min[1]


    def predict(self, x):
        """Calculate the probability of an unlabeled predictor variable
        having an outcome of 1.

        Parameters:
            x (float): a predictor variable with an unknown label.
        """
        # find sigma
        sigma = 1 / (1 + np.exp(-(self.b0 + self.b1*x)))
        # Save sigma as an attribute
        self.sigma = sigma


# Problem 6
def prob6(filename="challenger.npy", guess=np.array([20., -1.])):
    """Return the probability of O-ring damage at 31 degrees Farenheit.
    Additionally, plot the logistic curve through the challenger data
    on the interval [30, 100].

    Parameters:
        filename (str): The file to perform logistic regression on.
                        Defaults to "challenger.npy"
        guess (array): The initial guess for beta.
                        Defaults to [20., -1.]
    """
    # find the domain
    dom = np.linspace(30, 100, 500)
    # load in the data
    data = np.load(filename)
    # create x and y vectors
    x = data[:, 0]
    y = data[:, 1]
    # call the class we just created
    logreg = LogisticRegression1D()
    # find the optimal betas using the fit method
    logreg.fit(x, y, guess)
    # predict the probability using the predict method
    logreg.predict(dom)
    # plot the probability of ring damage against temperature
    plt.plot(dom, logreg.sigma)
    logreg.predict(31) # prob of damage at 31 degrees
    plt.scatter(x, y, label="Previous Damage")
    plt.scatter(31, logreg.sigma, label="P(Damage) at Launch")
    plt.title("Probability of O-ring Damage")
    plt.ylabel("O-Ring Damage")
    plt.xlabel("Temperature")
    plt.legend()
    plt.show()

    return logreg.sigma




def test1():
    f = lambda x: x[0]**4 + x[1]**4 + x[2]**4
    Df = lambda x: np.array([4*x[0]**3, 4*x[1]**3, 4*x[2]**3])
    print(steepest_descent(f, Df, x0 = np.array([1, 1, 2]), tol=1e-10))

def test2():
    Q = np.array([[2, 0], [0, 4]])
    b = np.array([1, 8])
    x0 = np.array([1, 3])
    f = lambda x: x[0]**2 + 2*x[1]**2 - x[0] - 8*x[1]
    Df = lambda x: np.array([2*x[0] - 1, 4*x[1] - 8])
    print(conjugate_gradient(Q, b, x0))
    print(steepest_descent(f, Df, x0))

if __name__ == "__main__":
    # test1()
    # test2()
    # print(prob4())
    prob6()