# polynomial_interpolation.py
"""Volume 2: Polynomial Interpolation.
Will Martin
Section 2
1/22/2025
"""

import numpy as np
import sympy as sy
from numpy.fft import fft
from scipy.interpolate import BarycentricInterpolator
from scipy import linalg as la
from matplotlib import pyplot as plt

# Problems 1 and 2
def lagrange(xint, yint, points):
    """Find an interpolating polynomial of lowest degree through the points
    (xint, yint) using the Lagrange method and evaluate that polynomial at
    the specified points.

    Parameters:
        xint ((n,) ndarray): x values to be interpolated.
        yint ((n,) ndarray): y values to be interpolated.
        points((m,) ndarray): x values at which to evaluate the polynomial.

    Returns:
        ((m,) ndarray): The value of the polynomial at the specified points.
    """
    length_x = len(xint)                #find the length of the inputted array
    n = len(points)
    denominator = []                    #initialize the denominator
    for i in range(length_x):           #iterate through the x array
        temp = [xint[i] - xint[k] for k in range(length_x)]     #use lagrange to find the denominator
        new = np.delete(temp, i)        #delete the instance where i=k
        denominator.append(np.prod(new))
    L = [0] * length_x 
    for j in range(length_x):           #iterate through the x values again
        array = []                      #initialize the array
        for point in points:            #iterate through the inputted points
            product = [point - xint[y] for y in range(length_x)] #use lagrange to find the numerator
            new2 = np.delete(product, j) #strike out k=j
            array.append(np.prod(new2) / denominator[j]) #combine the 2
        L[j] = (array)
    m = np.array(L)
    poly = []
    #get the lagrange estimation for the polynomial:
    for f, val in enumerate(points):
        col = m[:,f]
        new3 = col * yint
        poly.append(np.sum(new3))
    return poly




# Problems 3 and 4
class Barycentric:
    """Class for performing Barycentric Lagrange interpolation.

    Attributes:
        w ((n,) ndarray): Array of Barycentric weights.
        n (int): Number of interpolation points.
        x ((n,) ndarray): x values of interpolating points.
        y ((n,) ndarray): y values of interpolating points.
    """

    def __init__(self, xint, yint):
        """Calculate the Barycentric weights using initial interpolating points.

        Parameters:
            xint ((n,) ndarray): x values of interpolating points.
            yint ((n,) ndarray): y values of interpolating points.
        """
        self.xint = xint                    #initialize xint
        self.yint = yint                    #initialize yint
        n = len(self.xint)                  #find the length
        #Use the algorithms given in the lab to calculate barycentric weights:
        w = np.ones(n)                      
        C = (np.max(self.xint) - np.min(self.xint)) / 4
        shuffle = np.random.permutation(n-1)
        for j in range(n):
            temp = (self.xint[j] - np.delete(self.xint, j)) / C
            temp = temp[shuffle]
            w[j] /= np.prod(temp)
        self.weights = w #create an attribute for the weights

    def __call__(self, points):
        """Using the calcuated Barycentric weights, evaluate the interpolating polynomial
        at points.

        Parameters:
            points ((m,) ndarray): Array of points at which to evaluate the polynomial.

        Returns:
            ((m,) ndarray): Array of values where the polynomial has been computed.
        """
        denominator = []            #initialize denominaotr and numerator
        numerator = []
        n = len(self.xint)          #find the length of the x vector
        for point in points:        #iterate through the points
            #Use the lab pdf to find the numerator and denominator of barycentric interpolation
            temp = [self.weights[i] / (point - self.xint[i]) for i in range(n)]
            numerator.append(np.sum(temp))
            temp1 = [self.weights[i] / (point - self.xint[i]) for i in range(n)]
            denominator.append(np.sum(temp1))
        qt = len(denominator)   
        #combine to form the polynomial
        poly = [numerator[j] / denominator[j] for j in range(qt)]
        return poly

    # Problem 4
    def add_weights(self, xint, yint):
        """Update the existing Barycentric weights using newly given interpolating points
        and create new weights equal to the number of new points.

        Parameters:
            xint ((m,) ndarray): x values of new interpolating points.
            yint ((m,) ndarray): y values of new interpolating points.
        """
        #iterate through the length of the array
        #calculate the new eights, then update the old weights
        #then add the weights to the x and y arrays
        for i in range(len(xint)):
            w1 = 1 /np.prod([xint[i] - self.xint])
            self.weights /= (self.xint - xint[i])
            self.weights = np.concatenate((self.weights, np.array([w1])))
            self.xint = np.concatenate((self.xint, np.array([xint[i]])))
            self.yint = np.concatenate((self.yint, np.array([yint[i]])))


# Problem 5
def prob5():
    """For n = 2^2, 2^3, ..., 2^8, calculate the error of intepolating Runge's
    function on [-1,1] with n points using SciPy's BarycentricInterpolator
    class, once with equally spaced points and once with the Chebyshev
    extremal points. Plot the absolute error of the interpolation with each
    method on a log-log plot.
    """
    dom = np.linspace(-1, 1, 400) #set the domain
    ns = [2**i for i in range(2,9)]
    error = []
    errors_cheb = []
    runge = 1 / (1 + 25 * dom**2) #the true values of runge's function
    for n in ns: #iterate through the n values
        x_eq = np.linspace(-1, 1, n) 
        y_eq = 1 / (1 + 25 * x_eq**2) 
        interp = BarycentricInterpolator(x_eq, y_eq) #interpolate using the scipy function
        approx = interp(dom)
        if np.any(np.isnan(approx)) or np.any(np.isinf(approx)):#check for NaNs or Infs
            error_eq = np.inf
        else:
            error_eq = la.norm(runge - approx, ord=np.inf)
        error.append(error_eq)
        #do this for the chebyshev extremizer points
        chebx = np.cos((2 * np.arange(n) + 1) / (2 * n) * np.pi)
        cheby = 1 / (1 + 25 * chebx**2)
        cheb_interp = BarycentricInterpolator(chebx, cheby) #interpolate using the scipy function
        approx_ch = cheb_interp(dom)
        #check for NaNs or Infs
        if np.any(np.isnan(approx_ch)) or np.any(np.isinf(approx_ch)):
            error_ch = np.inf
        else:
            error_ch = la.norm(runge - approx_ch, ord=np.inf)
        errors_cheb.append(error_ch)

    #plot the errors:
    plt.figure()
    plt.loglog(ns, error, label = 'Uniform')
    plt.loglog(ns, errors_cheb, label = 'Extrema')
    plt.xlabel('Number of points')
    plt.ylabel('Error')
    plt.show()




# Problem 6
def chebyshev_coeffs(f, n):
    """Obtain the Chebyshev coefficients of a polynomial that interpolates
    the function f at n points.

    Parameters:
        f (function): Function to be interpolated.
        n (int): Number of points at which to interpolate.

    Returns:
        coeffs ((n+1,) ndarray): Chebyshev coefficients for the interpolating polynomial.
    """
    y = np.cos((np.pi * np.arange(2*n)) / n) #define the extremizers
    samples = f(y)                           #find the values

    coeffs = np.real(fft(samples))[:n+1] / n #use the fft to find the coefficients
    coeffs[0] = coeffs[0]/2                  #set the coefficients
    coeffs[n] = coeffs[n]/2

    return coeffs


# Problem 7
def prob7(n):
    """Interpolate the air quality data found in airdata.npy using
    Barycentric Lagrange interpolation. Plot the original data and the
    interpolating polynomial.

    Parameters:
        n (int): Number of interpolating points to use.
    """
    data = np.load('airdata.npy') #read in the dataset
    f = lambda a, b , n: .5*((a+b) + (b-a) * np.cos(np.arange(n+1) * np.pi / n))
    a, b = 0, len(data) - 1/24 #define the range
    domain = np.linspace(a, b, len(data)) #create the domain
    points = f(a, b, n) #evaluate the function over the range
    indices = np.clip(np.round(points).astype(int), 0, len(data) - 1)
    vals = data[indices]
    interp = BarycentricInterpolator(points, vals) #interpolate using the scipy function
    interp_val = interp(domain) #find the values using the domain
    #plot the data and the interpolation:
    plt.figure()
    plt.subplot(121)         
    plt.plot(domain, data, label='og_data')
    plt.title("Data")
    plt.subplot(122)
    plt.title("Interpolation")
    plt.plot(domain, interp_val, label='interpolating polynomial')
    plt.show()




if __name__ == '__main__':
    # #code to test problems 1 and 2:
    # x = sy.symbols('x')
    # domain = np.linspace(-1, 1, 200) 
    # runge = 1 / (1 + 25*(x**2))  
    # f = sy.lambdify(x, runge, "numpy")
    # x_vals = np.linspace(-1, 1, 11)
    # y_vals = f(x_vals)
    # interpol = lagrange(x_vals, y_vals, domain)   
    # plt.plot(domain, f(domain))
    # plt.plot(domain, interpol)
    # plt.show()
    #code to test problems 3 and 4
    # n = 11
    # runge = lambda x: 1 / (1 + 25 * x**2)
    # x_og = np.linspace(-1, 1, n)
    # x1 = x_og[1::2]
    # x2 = x_og[::2]
    # domain = np.linspace(-1, 1, 1000)
    # bary = Barycentric(x1, runge(x1))
    # bary1 = Barycentric(x_og, runge(x_og))
    # plt.plot(domain, bary1(domain),linewidth=6, label='Not added')
    # plt.plot(domain, runge(domain), label='Original')
    # plt.plot(domain, bary(domain), label='Odd Points, n = ' + str(n))
    # bary.add_weights(x2, runge(x2))
    # plt.plot(domain, bary(domain),'k', label='All points, n = ' + str(n))
    # plt.legend(loc='best')
    # plt.show()
    # prob5()
    prob7(50)