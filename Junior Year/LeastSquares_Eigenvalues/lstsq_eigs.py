# lstsq_eigs.py
"""Volume 1: Least Squares and Computing Eigenvalues.
Will Martin
Section 2
11/6/2024
"""

import numpy as np
from cmath import sqrt
from scipy import linalg as la
from matplotlib import pyplot as plt


# Problem 1
def least_squares(A, b):
    """Calculate the least squares solutions to Ax = b by using the QR
    decomposition.

    Parameters:
        A ((m,n) ndarray): A matrix of rank n <= m.
        b ((m, ) ndarray): A vector of length m.

    Returns:
        x ((n, ) ndarray): The solution to the normal equations.
    """
    Q, R = la.qr(A, mode="economic") #qr decomposition
    QTb = Q.T @ b #Q transpose and b
    x = la.solve_triangular(R, QTb) #use the la package
    return x
    
    


# Problem 2
def line_fit():
    """Find the least squares line that relates the year to the housing price
    index for the data in housing.npy. Plot both the data points and the least
    squares line.
    """
    data = np.load('housing.npy') #read in data
    years = data[:, 0] #years in the first
    price_i =data[:,1] #price index in the second
    A = np.column_stack((years, np.ones_like(years))) # set the A matrix
    b = price_i #b vector
    solution = least_squares(A, b) #calculate the least squares
    slope, intercept = solution 

    plt.figure(figsize=(10,6)) # plot the line and scatter plot
    plt.scatter(years, price_i, label = "Data")
    plt.plot(years, slope*years+intercept, color = "red", label = "least squares line")
    plt.xlabel("Year")
    plt.ylabel("Housing Price Index")
    plt.title("Least Squares fit of housing")
    plt.show()




# Problem 3
def polynomial_fit():
    """Find the least squares polynomials of degree 3, 6, 9, and 12 that relate
    the year to the housing price index for the data in housing.npy. Plot both
    the data points and the least squares polynomials in individual subplots.
    """
    data = np.load('housing.npy') #read in the data
    years = data[:, 0] #years in the first
    price_i = data[:,1] #price index in the second
    degrees = [3,6,9,12] #do this for the 4 different polynomials

    years_smooth = np.linspace(years.min(), years.max(), 500) #set the subplots
    fig, axes = plt.subplots(2,2,figsize=(10,6)) 
    axes = axes.flatten()

    for i, degree in enumerate(degrees): #iterate through the degrees
        A = np.vstack([years**i for i in range(degree, -1, -1)]).T # A matrix
        b = price_i #b vector
        coeff = la.lstsq(A,b)[0] #coefficients using the la package
        compare = np.polyfit(years, price_i, degree) #compare it to the polyfit function
        fitted_vals = np.polyval(coeff, years_smooth) #run the values on it
        fitted_vals_compare = np.polyval(compare, years_smooth)
        axes[i].scatter(years, price_i, color="blue", label="Data points") #plot the scatter plots and line fits
        axes[i].plot(years_smooth, fitted_vals, color="red", label=f"Degree {degree} Fit")
        axes[i].plot(years_smooth, fitted_vals_compare, color="green", label=f"Degree {degree} Fit")
        axes[i].set_title(f"Polynomial Degree {degree}")
        axes[i].set_xlabel("Year")
        axes[i].set_ylabel("Housing Price Index")
        axes[i].legend()
    plt.show()




def plot_ellipse(a, b, c, d, e):
    """Plot an ellipse of the form ax^2 + bx + cxy + dy + ey^2 = 1."""
    theta = np.linspace(0, 2*np.pi, 200)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    A = a*(cos_t**2) + c*cos_t*sin_t + e*(sin_t**2)
    B = b*cos_t + d*sin_t
    r = (-B + np.sqrt(B**2 + 4*A)) / (2*A)

    plt.plot(r*cos_t, r*sin_t)
    plt.gca().set_aspect("equal", "datalim")

# Problem 4
def ellipse_fit():
    """Calculate the parameters for the ellipse that best fits the data in
    ellipse.npy. Plot the original data points and the ellipse together, using
    plot_ellipse() to plot the ellipse.
    """
    data = np.load('ellipse.npy') #load in the data
    x = data[:,0]
    y = data[:,1]

    A = np.column_stack((x**2, x, x*y, y, y**2)) #set the A matrix
    b = -np.ones_like(x) # set the b vector

    coeffs, _, _, _ = la.lstsq(A,b) #run the la package to get the coefficients
    a, b, c, d, e = coeffs #set each to their coefficient

    plt.scatter(x, y, color="blue", label="Data points") #plot the scatter plot and best fit line
    plot_ellipse(a,b,c,d,e)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title("Fit Ellipse")
    plt.show()
    


# Problem 5
def power_method(A, N=20, tol=1e-12):
    """Compute the dominant eigenvalue of A and a corresponding eigenvector
    via the power method.

    Parameters:
        A ((n,n) ndarray): A square matrix.
        N (int): The maximum number of iterations.
        tol (float): The stopping tolerance.

    Returns:
        (float): The dominant eigenvalue of A.
        ((n,) ndarray): An eigenvector corresponding to the dominant
            eigenvalue of A.
    """
    m, n = np.shape(A) #sets the shape of A
    x0 = np.random.rand(n) #random x
    x0 = x0/ np.linalg.norm(x0) #normalize x

    for i in range(N): #iterate through N
        next = A@x0 #set the k+1 vector
        next = next/ np.linalg.norm(next) #normalize
        if np.linalg.norm(next-x0) < tol:
            break
        x0 = next #set x0 to k+1
    lambda_ = x0.T @ A @ x0
    return lambda_, x0




# Problem 6
def qr_algorithm(A, N=50, tol=1e-12):
    """Compute the eigenvalues of A via the QR algorithm.

    Parameters:
        A ((n,n) ndarray): A square matrix.
        N (int): The number of iterations to run the QR algorithm.
        tol (float): The threshold value for determining if a diagonal S_i
            block is 1x1 or 2x2.

    Returns:
        ((n,) ndarray): The eigenvalues of A.
    """
    m, n = np.shape(A) #set the shape of A
    S = la.hessenberg(A) #compute the hessenberg decomp of A
    for i in range(N): #iterate through n values
        Q, R = la.qr(S) #qr decomposition of S
        S = R@Q #set S to R*Q
    eigs = [] #initialize eig set
    i = 0
    while i<n: #loop through while i is less than n
        if i == n-1 or abs(S[i+1,i]) < tol:
            eigs.append(S[i,i]) #add to eig list
            i+=1 #up the count 1
        else:
            a = 1
            b = -(S[i,i] + S[i+1,i+1])
            c = S[i,i] * S[i+1,i+1] -S[i,i+1]*S[i+1,i]
            d = sqrt(b**2 - 4 * a * c)
            eig1 = (-b + d)/ (2*a)
            eig2 = (-b - d)/ (2*a)
            eigs.extend([eig1,eig2])
            i += 2 #up the count 2
    return eigs


