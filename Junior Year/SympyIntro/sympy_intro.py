# sympy_intro.py
"""Python Essentials: Introduction to SymPy.
Will Martin
Section 2
1/25/2025
"""

import sympy as sy
import numpy as np
from matplotlib import pyplot as plt

# Problem 1
def prob1():
    """Return an expression for

        (2/5)e^(x^2 - y)cosh(x+y) + (3/7)log(xy + 1).

    Make sure that the fractions remain symbolic.
    """
    x, y = sy.symbols('x y') # set x and y as sympy symbols
    #set f as the expression desired.
    #use rational, exp, cosh, and log sympy functions
    f = (sy.Rational(2, 5) * sy.exp(x**2 - y) * sy.cosh(x+y)) + (sy.Rational(3, 7) * sy.log(x * y + 1))
    return f


# Problem 2
def prob2():
    """Compute and simplify the following expression.

        product_(i=1 to 5)[ sum_(j=i to 5)[j(sin(x) + cos(x))] ]
    """
    x, i, j = sy.symbols('x i j', integer=True) # set x,i,j to integer symbols
    #Compute the inner sum with sy.summation
    inner = sy.summation(j * (sy.sin(x) + sy.cos(x)), (j, i, 5))
    #compute the outer product with sy.product from 1 to 5
    prod = sy.product(inner, (i, 1, 5))
    simplified = sy.simplify(prod) # simplify using the sympy function
    return simplified




# Problem 3
def prob3(N):
    """Define an expression for the Maclaurin series of e^x up to order N.
    Substitute in -y^2 for x to get a truncated Maclaurin series of e^(-y^2).
    Lambdify the resulting expression and plot the series on the domain
    y in [-2,2]. Plot e^(-y^2) over the same domain for comparison.
    """
    #set the symbols:
    x, y, n = sy.symbols('x y n', real=True)
    #Code the Maclaurin series expression:
    mac = sy.summation((x**n) / sy.factorial(n), (n, 0, N))
    #Sub -y^2 for x
    trunc = mac.subs(x, -y**2)
    #lambdify trunc and mac:
    f_series = sy.lambdify(y, trunc, modules='numpy')
    f_og = sy.lambdify(y, sy.exp(-y**2), modules='numpy')
    #set the domain
    y_vals = np.linspace(-2, 2, 500)
    #compute values
    y_series = f_series(y_vals)
    y_og = f_og(y_vals)
    #plot:
    plt.figure()
    plt.plot(y_vals, y_og, label='exact')
    plt.plot(y_vals, y_series, label=f"Maclaurin Series (Order {N})")
    plt.title("$e^{-y^2}$ vs Maclaurin Series")
    plt.xlabel("y")
    plt.ylabel("Value")
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.show()



# Problem 4
def prob4():
    """The following equation represents a rose curve in cartesian coordinates.

    0 = 1 - [(x^2 + y^2)^(7/2) + 18x^5 y - 60x^3 y^3 + 18x y^5] / (x^2 + y^2)^3

    Construct an expression for the nonzero side of the equation and convert
    it to polar coordinates. Simplify the result, then solve it for r.
    Lambdify a solution and use it to plot x against y for theta in [0, 2pi].
    """
    #set symbols:
    x, y, r, theta = sy.symbols('x y r theta')
    #expression:
    f = 1 - ((x**2 + y**2)**(sy.Rational(7, 2)) + 18*x**5*y - 60 * x**3 * y**3 + 18 * x * y**5) / (x**2 + y**2)**3
    #convert to polar:
    polar = f.subs({x: r*sy.cos(theta), y: r*sy.sin(theta)})
    #solve for r:
    solution = sy.solve(polar, r)
    #lambdify solution:
    r_func = sy.lambdify(theta, solution[0], modules='numpy')
    #plot the curve:
    theta_vals = np.linspace(0, 2*np.pi, 500)
    r_vals = r_func(theta_vals)
    x_vals = r_vals * np.cos(theta_vals)
    y_vals = r_vals * np.sin(theta_vals)
    plt.figure()
    plt.plot(x_vals, y_vals, label='Rose Curve')
    plt.title('Rose Curve')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()


# Problem 5
def prob5():
    """Calculate the eigenvalues and eigenvectors of the following matrix.

            [x-y,   x,   0]
        A = [  x, x-y,   x]
            [  0,   x, x-y]

    Returns:
        (dict): a dictionary mapping eigenvalues (as expressions) to the
            corresponding eigenvectors (as SymPy matrices).
    """
    # set the symbols
    x, y, lam = sy.symbols('x y lambda')
    # establish the matrix
    A = sy.Matrix([[x-y, x, 0],[x, x-y, x],[0, x, x-y]])
    # create a 3x3 identity matrix
    I = sy.eye(3)
    # set the characteristic equation
    eq = (A - lam * I).det()
    # solve to get the eigenvalue info
    eigen = sy.solve(eq, lam)
    # intialize a dictionary
    dictionary = {}
    # loop through and put the data into the dictionary
    for eig in eigen:
        eig_matrix = A - eig * I
        null = eig_matrix.nullspace()
        dictionary[eig] = null
    return dictionary



# Problem 6
def prob6():
    """Consider the following polynomial.

        p(x) = 2*x^6 - 51*x^4 + 48*x^3 + 312*x^2 - 576*x - 100

    Plot the polynomial and its critical points over [-5,5]. Determine which
    points are maxima and which are minima. Plot the maxima in one color and the
    minima in another color. Return the minima and maxima (x values) as two
    separate sets.

    Returns:
        (set): the local minima.
        (set): the local maxima.
    """
    # set x as a symbol
    x = sy.symbols('x')
    # set up the polynomial
    p_x = (2 * x**6) - (51 * x**4) + (48 * x**3) + (312 * x**2) - (576 * x) - 100
    # find the first derivative:
    p1 = sy.diff(p_x, x)
    # find the second derivative:
    p2 = sy.diff(p1, x)
    # find critical points:
    crits = [float(pt) for pt in sy.solve(p1, x) if pt.is_real]

    # initialize lists
    local_min = []
    local_max = []
    for crit in crits:
        deriv2 = p2.subs(x, crit)
        if float(deriv2) > 0:
            local_min.append(crit)
        elif float(deriv2) < 0:
            local_max.append(crit)
    
    # lambdify:
    p = sy.lambdify(x, p_x, 'numpy')
    x_vals = np.linspace(-5, 5, 500)
    y_vals = p(x_vals)

    # plot the function and the critical points:
    plt.figure()
    plt.plot(x_vals, y_vals, label='p(x)')
    plt.scatter(local_min, [p(x) for x in local_min], color='blue', label='Local Min')
    plt.scatter(local_max, [p(x) for x in local_max], color='red', label='Local Max')
    plt.title('P(x) and its critical points')
    plt.xlabel('x')
    plt.ylabel('p(x)')
    plt.grid()
    plt.show()

    return set(local_min), set(local_max)



# Problem 7
def prob7():
    """Calculate the volume integral of f(x,y,z) = (x^2 + y^2 + z^2)^2 over the
    sphere of radius r. Lambdify the resulting expression and plot the integral
    value for r in [0,3]. Return the value of the integral when r = 2.

    Returns:
        (float): the integral of f over the sphere of radius 2.
    """
    # set the x,y,z, and R symbols
    x, y, z = sy.symbols('x y z', integer=True)
    R = sy.symbols('R')
    # set the equation for f
    f = (x**2 + y**2 + z**2)**2
    #set the r, p, and t symbols
    r, p, t = sy.symbols('r p t')
    # create the matrix
    h = sy.Matrix([r*sy.sin(p)*sy.cos(t), r*sy.sin(p)*sy.sin(t), r*sy.cos(p)])
    # take the jacobian
    J = h.jacobian([r, t, p])
    # take the determinant
    det = sy.simplify(J.det())
    integrand = sy.simplify(f.subs({x: h[0], y: h[1], z: h[2]})) * (-det)
    integral = sy.integrate(integrand, (r, 0, R), (t, 0, 2*np.pi), (p, 0, np.pi))
    # lambdify
    lambdified = sy.lambdify(R, integral, 'numpy')
    #plot the function
    rs = np.linspace(0, 3, 100)
    plt.plot(rs, lambdified(rs))
    plt.title('Integral vs R')
    plt.xlabel('r')
    plt.ylabel("Integral")
    plt.show()
    
    return lambdified(2)





if __name__ == "__main__":
    #prob3(2)
    #prob4
    #print(prob5())
    #print(prob6())
    prob7()