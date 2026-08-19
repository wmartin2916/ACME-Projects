# quassian_quadrature.py
"""Volume 2: Gaussian Quadrature.
Will Martin
Section 2
1/29/2025
"""

import numpy as np
from scipy.stats import norm
from scipy import linalg as la
from scipy.integrate import quad
from matplotlib import pyplot as plt

class GaussianQuadrature:
    """Class for integrating functions on arbitrary intervals using Gaussian
    quadrature with the Legendre polynomials or the Chebyshev polynomials.
    """
    # Problems 1 and 3
    def __init__(self, n, polytype="legendre"):
        """Calculate and store the n points and weights corresponding to the
        specified class of orthogonal polynomial (Problem 3). Also store the
        inverse weight function w(x)^{-1} = 1 / w(x).

        Parameters:
            n (int): Number of points and weights to use in the quadrature.
            polytype (string): The class of orthogonal polynomials to use in
                the quadrature. Must be either 'legendre' or 'chebyshev'.

        Raises:
            ValueError: if polytype is not 'legendre' or 'chebyshev'.
        """
        # Raise ValueError if polytype is not chebyshev or legendre
        if polytype != 'legendre' and polytype != 'chebyshev':
            raise ValueError('polytype must be chebyshev or legendre')
        # Create attribute for numper of points and label:
        self.n_pts = n
        self.label = polytype
        #Check the label and assign function as an attribute:
        if self.label == 'legendre':
            f = lambda x: 1
            self.reciprocal = f
        if self.label == 'chebyshev':
            f = lambda x: np.sqrt(1 - (x**2))
            self.reciprocal = f
        #Save the points and weights as attributes using the function from problem 2
        self.pts, self.wts = self.points_weights(n)

    # Problem 2
    def points_weights(self, n):
        """Calculate the n points and weights for Gaussian quadrature.

        Parameters:
            n (int): The number of desired points and weights.

        Returns:
            points ((n,) ndarray): The sampling points for the quadrature.
            weights ((n,) ndarray): The weights corresponding to the points.
        """
        # Check the label and set the bk and mu accordingly
        if self.label == 'legendre':
            bk = [(k**2)/(4*(k**2)-1) for k in range(1,n+1)]
            mu = 2
        else:
            bk = [1/4 for k in range(1,n+1)]
            bk[0] = 1/2
            mu = np.pi
        # Take the squareroot of the bks
        bk = np.sqrt(bk)
        # create the jacobian matrix of ak
        j = np.zeros((n, n))
        # Add the bk to the jacobian matrix given
        j[0, 1] = bk[0]
        for i in range(1, n-1):
            j[i, i-1] = bk[i-1]
            j[i, i+1] = bk[i]
        j[n-1, n-2] = bk[n-2]
        # find the eigenvalues and eigenvectors
        eig, eigvec = la.eig(j)
        # intialize weights
        weights = []
        # quadrature:
        points = np.array(eig)
        for vec in eigvec.T:
            weights.append(((vec[0])**2) * mu)
        
        return points, weights



    # Problem 3
    def basic(self, f):
        """Approximate the integral of a f on the interval [-1,1]."""
        # find the quadrature points
        fpt = f(self.pts)
        # w is the reciprocal of the points
        wpt = self.reciprocal(self.pts)
        # g is the product of f and w
        gpt = fpt * wpt
        # take the dot product
        i = self.wts @ gpt
        return i

    # Problem 4
    def integrate(self, f, a, b):
        """Approximate the integral of a function on the interval [a,b].

        Parameters:
            f (function): Callable function to integrate.
            a (float): Lower bound of integration.
            b (float): Upper bound of integration.

        Returns:
            (float): Approximate value of the integral.
        """
        # define h(x) using the formula
        h_x = lambda x: f(((b-a)/2)*x+((a+b)/2))
        # use the quadrature formula for integration
        return ((b-a)/2) * self.basic(h_x)



    # Problem 6.
    def integrate2d(self, f, a1, b1, a2, b2):
        """Approximate the integral of the two-dimensional function f on
        the interval [a1,b1]x[a2,b2].

        Parameters:
            f (function): A function to integrate that takes two parameters.
            a1 (float): Lower bound of integration in the x-dimension.
            b1 (float): Upper bound of integration in the x-dimension.
            a2 (float): Lower bound of integration in the y-dimension.
            b2 (float): Upper bound of integration in the y-dimension.

        Returns:
            (float): Approximate value of the integral.
        """
        # define h using the formula
        h_x = lambda x, y: f(((b1-a1)/2)*x+((a1+b1)/2), ((b2-a2)/2)*y+((a2+b2)/2))
        # defiine g using the weights and h
        g_x = lambda x, y: h_x(x,y) * self.reciprocal(x) * self.reciprocal(y)
        # intialize the integral value
        integral = 0
        # iterate through the number of points and calculate the sum using the quadrature formula
        for i in range(self.n_pts):
            for j in range(self.n_pts):
                integral += self.wts[i] * self.wts[j] * g_x(self.pts[i], self.pts[j])
        # Return the value multiplied by the constant
        return integral * (b1-a1) * (b2-a2) / 4




# Problem 5
def prob5():
    """Use scipy.stats to calculate the "exact" value F of the integral of
    f(x) = (1/sqrt(2 pi))e^((-x^2)/2) from -3 to 2. Then repeat the following
    experiment for n = 5, 10, 15, ..., 50.
        1. Use the GaussianQuadrature class with the Legendre polynomials to
           approximate F using n points and weights. Calculate and record the
           error of the approximation.
        2. Use the GaussianQuadrature class with the Chebyshev polynomials to
           approximate F using n points and weights. Calculate and record the
           error of the approximation.
    Plot the errors against the number of points and weights n, using a log
    scale for the y-axis. Finally, plot a horizontal line showing the error of
    scipy.integrate.quad() (which doesn’t depend on n).
    """
    # calculate the actual value of the integral
    actual = norm.cdf(2) - norm.cdf(-3)   
    # initialize error lists         
    l_errors = []                                    
    c_errors = []
    # set f according to the formula
    f = lambda x: (1 / (np.sqrt(2*np.pi))) * np.exp(-1 * (x**2) / 2)
    # find the error for the scipy performed integral
    s_error = np.abs(actual - quad(f, -3, 2)[0])  

    # set the n values to be used
    n_vals = np.arange(1, 11) * 5
    # horizontal line showing error
    s = np.ones_like(n_vals) * s_error                    
    # iterate through the n values
    for n in n_vals:
        legend = GaussianQuadrature(n, "legendre")
        cheby = GaussianQuadrature(n, "chebyshev")
        # Calculate each error
        l_errors.append(np.abs(actual - legend.integrate(f, -3, 2)))            
        c_errors.append(np.abs(actual - cheby.integrate(f, -3, 2)))
    # plot everything:
    plt.plot(n_vals, l_errors, label="Legendre")                         
    plt.plot(n_vals, c_errors, label="Chebyshev")
    plt.plot(n_vals, s)
    plt.xlabel("n")
    plt.ylabel("Error")
    plt.legend()
    plt.yscale("log")
    plt.show()

if __name__ == "__main__":
    prob5()