# differentiation.py
"""Volume 1: Differentiation.
Will Martin
Section 2
2/2/2025
"""

import time
import numpy as np
import sympy as sy
from matplotlib import pyplot as plt

from jax import numpy as jnp
from jax import grad


# Problem 1
def prob1():
    """Return the derivative of (sin(x) + 1)^sin(cos(x)) using SymPy."""
    # define x as a symbol
    x = sy.symbols('x')
    # take the derivative of the given function
    derivative = sy.diff((sy.sin(x) + 1)**(sy.sin(sy.cos(x))))
    # return a lambdified version of the derivative
    return sy.lambdify(x, derivative, 'numpy')


# Problem 2
def fdq1(f, x, h=1e-5):
    """Calculate the first order forward difference quotient of f at x."""
    # using the formula ofr first order forward
    return (f(x+h) -f(x)) / h

def fdq2(f, x, h=1e-5):
    """Calculate the second order forward difference quotient of f at x."""
    # using the order for second order forward
    return (-3*f(x) + 4*f(x + h) - f(x + 2*h)) / (2*h)

def bdq1(f, x, h=1e-5):
    """Calculate the first order backward difference quotient of f at x."""
    # using the formula for first order backward
    return (f(x) - f(x - h)) / h

def bdq2(f, x, h=1e-5):
    """Calculate the second order backward difference quotient of f at x."""
    # using the formula for second order backward
    return (3*f(x) - 4*f(x - h) + f(x - 2*h)) / (2*h)

def cdq2(f, x, h=1e-5):
    """Calculate the second order centered difference quotient of f at x."""
    # using the formula for second order centered
    return (f(x + h) - f(x - h)) / (2*h)

def cdq4(f, x, h=1e-5):
    """Calculate the fourth order centered difference quotient of f at x."""
    # using the formula for fourth order centered
    return (f(x - 2*h) - 8*f(x - h) + 8*f(x + h) - f(x + 2*h)) / (12*h)


# Problem 3
def prob3(x0):
    """Let f(x) = (sin(x) + 1)^(sin(cos(x))). Use prob1() to calculate the
    exact value of f'(x0). Then use fdq1(), fdq2(), bdq1(), bdq2(), cdq1(),
    and cdq2() to approximate f'(x0) for h=10^-8, 10^-7, ..., 10^-1, 1.
    Track the absolute error for each trial, then plot the absolute error
    against h on a log-log scale.

    Parameters:
        x0 (float): The point where the derivative is being approximated.
    """
    x = sy.symbols('x')
    # create the sample space of h values
    h_vals = np.logspace(-8, 0, 9)
    # compute the derivative using prob1
    exact_x = prob1()
    exact = exact_x(x0)
    # define the function f
    f = lambda x: (sy.sin(x) + 1) ** sy.sin(sy.cos(x))
    f = sy.lambdify(x, f(x))
    # initialize a dictionary of errors
    errors = {
        "forward 1st": [],
        "forward 2nd": [],
        "backward 1st": [],
        "backward 2nd": [],
        "centered 2nd": [],
        "centered 4th": []
    }
    # iterate through the h values and append errors to empty lists
    for h in h_vals:
        errors["forward 1st"].append(abs(fdq1(f, x0, h) - exact))
        errors["forward 2nd"].append(abs(fdq2(f, x0, h) - exact))
        errors["backward 1st"].append(abs(bdq1(f, x0, h) - exact))
        errors["backward 2nd"].append(abs(bdq2(f, x0, h) - exact))
        errors["centered 2nd"].append(abs(cdq2(f, x0, h) - exact))
        errors["centered 4th"].append(abs(cdq4(f, x0, h) - exact))
    # plot the errors against the h values
    for method, error_values in errors.items():
        plt.loglog(h_vals, error_values, '-o', label=method)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("h")
    plt.ylabel("Abs Error")
    plt.title(f"Abs Error vs h for f'(x) at x0={x0}")
    plt.legend()
    plt.show()
    


# Problem 4
def prob4():
    """The radar stations A and B, separated by the distance 500m, track a
    plane C by recording the angles alpha and beta at one-second intervals.
    Your goal, back at air traffic control, is to determine the speed of the
    plane.

    Successive readings for alpha and beta at integer times t=7,8,...,14
    are stored in the file plane.npy. Each row in the array represents a
    different reading; the columns are the observation time t, the angle
    alpha (in degrees), and the angle beta (also in degrees), in that order.
    The Cartesian coordinates of the plane can be calculated from the angles
    alpha and beta as follows.

    x(alpha, beta) = a tan(beta) / (tan(beta) - tan(alpha))
    y(alpha, beta) = (a tan(beta) tan(alpha)) / (tan(beta) - tan(alpha))

    Load the data, convert alpha and beta to radians, then compute the
    coordinates x(t) and y(t) at each given t. Approximate x'(t) and y'(t)
    using a first order forward difference quotient for t=7, a first order
    backward difference quotient for t=14, and a second order centered
    difference quotient for t=8,9,...,13. Return the values of the speed at
    each t.
    """
    # read in the data
    data = np.load("plane.npy")
    # assign the t values
    t_values = data[:, 0]
    # assign the alphas and betas as radians
    alpha = np.deg2rad(data[:, 1])
    beta = np.deg2rad(data[:, 2])
    # distance between the stations = 500 m
    a = 500
    # compute x(t) and y(t):
    x = a * np.tan(beta) / (np.tan(beta) - np.tan(alpha))
    y = (a * np.tan(beta) * np.tan(alpha)) / (np.tan(beta) - (np.tan(alpha)))
    # initialize velocity arrays:
    v_x = np.zeros_like(x)
    v_y = np.zeros_like(y)
    # compute derivatives:
    for i in range(len(t_values)):
        if i == 0:
            v_x[i] = (x[i+1] - x[i]) / (t_values[i+1] - t_values[i])
            v_y[i] = (y[i+1] - y[i]) / (t_values[i+1] - t_values[i])
        elif i == len(t_values) - 1:
            v_x[i] = (x[i] - x[i-1]) / (t_values[i] - t_values[i-1])
            v_y[i] = (y[i] - y[i-1]) / (t_values[i] - t_values[i-1])
        else:
            v_x[i] = (x[i+1] - x[i-1]) / (t_values[i+1] - t_values[i-1])
            v_y[i] = (y[i+1] - y[i-1]) / (t_values[i+1] - t_values[i-1])
    # compute the speed:
    speed = np.sqrt(v_x**2 + v_y**2)
    return speed



# Problem 5
def jacobian_cdq2(f, x, h=1e-5):
    """Approximate the Jacobian matrix of f:R^n->R^m at x using the second
    order centered difference quotient.

    Parameters:
        f (function): the multidimensional function to differentiate.
            Accepts a NumPy (n,) ndarray and returns an (m,) ndarray.
            For example, f(x,y) = [x+y, xy**2] could be implemented as follows.
            >>> f = lambda x: np.array([x[0] + x[1], x[0] * x[1]**2])
        x ((n,) ndarray): the point in R^n at which to compute the Jacobian.
        h (float): the step size in the finite difference quotient.

    Returns:
        ((m,n) ndarray) the Jacobian matrix of f at x.
    """
    # find the dimensions
    n = len(x)
    m = len(f(x))
    # initialize the jacobian matrix
    J = np.zeros((m, n))
    # initialize the identity matrix
    I = np.eye(n)
    # iterate through j values
    for j in range(n):
        # compute the forward and backward
        forward = x + h * I[:, j]
        backward = x - h * I[:, j]
        # find the centered difference quotient
        J[:, j] = (f(forward) - f(backward)) / (2*h)
    return J



# Problem 6
def cheb_poly(x, n):
    """Compute the nth Chebyshev polynomial at x.

    Parameters:
        x (jax.ndarray): the points to evaluate T_n(x) at.
        n (int): The degree of the polynomial.
    """
    # check if n = 0 and return 1
    if n == 0:
        return jnp.ones_like(x)
    # check if n = 1 and return x
    elif n == 1:
        return x
    # if n != 0,1 , return the recursive definition of the chebyshev polynomial
    else:
        return 2 * x * cheb_poly(x, n-1) - cheb_poly(x, n-2)
    


def prob6():
    """Use JAX and cheb_poly() to create a function for the derivative
    of the Chebyshev polynomials, and use that function to plot the derivatives
    over the domain [-1,1] for n=0,1,2,3,4.
    """
    #evalute the derivative using the previous function and JAX
    cheby_deriv = jnp.vectorize(grad(cheb_poly))
    # define the domain
    x_values = jnp.linspace(-1, 1, 200)
    # Plot the derivatives over the domain: 
    plt.figure()
    # iterate through n=0,1,2,3,4
    for n in range(5):
        # set the y values using the derivatve and the ns
        y = cheby_deriv(x_values, n)
        # plot for each n
        plt.plot(x_values, y, label=f"Tn'(x), n = {n}")
    plt.xlabel('x')
    plt.ylabel("Tn'(x), n = {n}")
    plt.title("Derivatives of Chebyshev")
    plt.legend()
    plt.show()



# Problem 7
def prob7(N=200):
    """
    Let f(x) = (sin(x) + 1)^sin(cos(x)). Perform the following experiment N
    times:

        1. Choose a random value x0.
        2. Use prob1() to calculate the "exact" value of f′(x0). Time how long
            the entire process takes, including calling prob1() (each
            iteration).
        3. Time how long it takes to get an approximation of f'(x0) using
            cdq4(). Record the absolute error of the approximation.
        4. Time how long it takes to get an approximation of f'(x0) using
            JAX (calling grad() every time). Record the absolute error of
            the approximation.

    Plot the computation times versus the absolute errors on a log-log plot
    with different colors for SymPy, the difference quotient, and JAX.
    For SymPy, assume an absolute error of 1e-18.
    """
    # Create f(x)
    f_x = lambda x: (jnp.sin(x) + 1) ** (jnp.sin(jnp.cos(x)))
    # initialize dictionaries
    symp = dict()
    centered = dict()
    jax = dict()
    # iterate through the N values and perform the experiment:
    for n in range(N):
        # pick a random x0:
        x0 = np.random.rand() * 2 * np.pi
        # Time all of the different methods:
        start = time.time()
        sympy_f = prob1()(x0)
        # sympy_f_x = sympy_f(x0)
        s_time = time.time() - start
        start2 = time.time()
        centered_f = cdq4(f_x, x0)
        c_time = time.time() - start2
        start3 = time.time()
        jax_f = grad(f_x)(x0)
        j_time = time.time() - start3
        # find the errors
        s_error = 1e-18
        c_error = np.abs(centered_f - sympy_f)
        j_error = np.abs(jax_f - sympy_f)
        # append the values to the dictionaries
        symp[s_time] = s_error
        centered[c_time] = c_error
        jax[j_time] = j_error
    
    # plot the points:
    plt.scatter(symp.keys(), symp.values(),label='Sympy', color='pink')
    plt.scatter(centered.keys(), centered.values(), label='Difference Quotient', color='gray')
    plt.scatter(jax.keys(), jax.values(), label='JAX', color='yellow')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Time vs Error')
    plt.xlabel('Time')
    plt.ylabel('Error')
    plt.legend()
    plt.show()



    



if __name__ == "__main__":
    # print(prob1())
    # prob3(1)
    # prob6()
    # prob7()
    pass