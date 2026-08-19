# iterative_solvers.py
"""Volume 1: Iterative Solvers.
Will Martin
Section 2
4/14/2025
"""

import numpy as np
from scipy import sparse
from scipy import linalg as la
from matplotlib import pyplot as plt

# Helper function
def diag_dom(n, num_entries=None, as_sparse=False):
    """Generate a strictly diagonally dominant (n, n) matrix.

    Parameters:
        n (int): The dimension of the system.
        num_entries (int): The number of nonzero values.
            Defaults to n^(3/2)-n.
        as_sparse: If True, an equivalent sparse CSR matrix is returned.

    Returns:
        A ((n,n) ndarray): A (n, n) strictly diagonally dominant matrix.
    """
    if num_entries is None:
        num_entries = int(n**1.5) - n

    A = sparse.dok_array((n, n))
    rows = np.random.choice(n, size=num_entries)
    cols = np.random.choice(n, size=num_entries)
    data = np.random.randint(-4, 4, size=num_entries)

    for i in range(num_entries):
        A[rows[i], cols[i]] = data[i]
    B = A.tocsr()               # convert to row format for the next step
    for i in range(n):
        for i in range(n):
            A[i, i] = np.abs(B[i:i+1, :].toarray()).sum() + 1

    return A.tocsr() if as_sparse else A.toarray()

# Problems 1 and 2
def jacobi(A, b, tol=1e-8, maxiter=100, plot=False):
    """Calculate the solution to the system Ax = b via the Jacobi Method.

    Parameters:
        A ((n,n) ndarray): A square matrix.
        b ((n ,) ndarray): A vector of length n.
        tol (float): The convergence tolerance.
        maxiter (int): The maximum number of iterations to perform.

    Returns:
        ((n,) ndarray): The solution to system Ax = b.
    """
    # initialize x0
    x0 = np.zeros_like(b, dtype=float)
    # create the diag matrix D
    d = np.diag(A)
    # initialize an error list
    errors = []
    converged = False
    # iterate through and use the formula given:
    for _ in range(maxiter):
        r = b - A @ x0
        x1 = x0 + r / d
        # add error
        errs = np.linalg.norm(r, ord=np.inf)
        errors.append(errs)
        # make sure vectors are within tolerance
        if np.linalg.norm(x1 - x0, ord=np.inf) < tol:
            converged == True
            # update x0
            x0 = x1
            break
    # plot the convergence if plot=True
    if plot:
        plt.plot(range(len(errors)), errors)
        plt.title("Jacobi Convergence")
        plt.xlabel("Iteration")
        plt.ylabel("Error")
        plt.show()

    return x1



# Problem 3
def gauss_seidel(A, b, tol=1e-8, maxiter=100, plot=False):
    """Calculate the solution to the system Ax = b via the Gauss-Seidel Method.

    Parameters:
        A ((n, n) ndarray): A square matrix.
        b ((n, ) ndarray): A vector of length n.
        tol (float): The convergence tolerance.
        maxiter (int): The maximum number of iterations to perform.
        plot (bool): If true, plot the convergence rate of the algorithm.

    Returns:
        x ((n,) ndarray): The solution to system Ax = b.
    """
    # initialize n
    n = len(b)
    # initialize x0
    x0 = np.zeros_like(b, dtype=float)
    # initialize an error list
    errors = []
    converged = False
    # iterate through and use the formula given:
    for k in range(maxiter):
        x_ = x0.copy()
        for i in range(n):
            sig = 0
            for j in range(n):
                if j!= i :
                    sig += A[i, j] * x0[j]
                x0[i] = (b[i] - sig) / A[i, i]
        r = b - A @ x0
        # add error
        errs = np.linalg.norm(r, ord=np.inf)
        errors.append(errs)
        # make sure vectors are within tolerance
        if np.linalg.norm(x0 - x_, ord=np.inf) < tol:
            converged == True
            break
    # plot the convergence if plot=True
    if plot:
        plt.plot(range(len(errors)), errors)
        plt.title("Jacobi Convergence")
        plt.xlabel("Iteration")
        plt.ylabel("Error")
        plt.show()

    return x0




# Problem 4
def gauss_seidel_sparse(A, b, tol=1e-8, maxiter=100):
    """Calculate the solution to the sparse system Ax = b via the Gauss-Seidel
    Method.

    Parameters:
        A ((n, n) csr_array): A (n, n) sparse CSR matrix.
        b ((n, ) ndarray): A vector of length n.
        tol (float): The convergence tolerance.
        maxiter (int): the maximum number of iterations to perform.

    Returns:
        x ((n,) ndarray): The solution to system Ax = b.
    """
    # initialize n:
    n = A.shape[0]
    # initialize x0
    x0 = np.zeros_like(b, dtype=float)
    # loop through maxiter:
    for _ in range(maxiter):
        x_ = x0.copy()
        for i in range(n):
            # use the code given in the lab file
            rowstart = A.indptr[i]
            rowend = A.indptr[i+1]
            row_indices = A.indices[rowstart:rowend]
            row_data = A.data[rowstart:rowend]
            diagonal_val = 0.0
            sum_off_diag = 0.0 # iterate through the indices
            for col, val in zip(row_indices, row_data):
                if col == i:
                    diagonal_val = val
                else:
                    sum_off_diag += val * x0[col]
            x0[i] = (b[i] - sum_off_diag) / diagonal_val
        if np.linalg.norm(x0 - x_, ord=np.inf) < tol:
            break
    return x0



# Problem 5
def sor(A, b, omega, tol=1e-8, maxiter=100):
    """Calculate the solution to the system Ax = b via Successive Over-
    Relaxation.

    Parameters:
        A ((n, n) csr_array): A (n, n) sparse matrix.
        b ((n, ) Numpy Array): A vector of length n.
        omega (float in [0,1]): The relaxation factor.
        tol (float): The convergence tolerance.
        maxiter (int): The maximum number of iterations to perform.

    Returns:
        ((n,) ndarray): The solution to system Ax = b.
        (bool): Whether or not Newton's method converged.
        (int): The number of iterations computed.
    """
    # set n
    n = A.shape[0]
    # set x0
    x0 = np.zeros_like(b, dtype=float)
    converged = False
    # iterate through maxiter
    for k in range(maxiter):
        # set x_
        x_ = x0.copy()
        # iterate through n and use code from lab file
        for i in range(n):
            rowstart = A.indptr[i]
            rowend   = A.indptr[i+1]
            row_indices = A.indices[rowstart:rowend]
            row_data    = A.data[rowstart:rowend]
            diagonal_val = 0.0
            sum_off_diag = 0.0
            for col, val in zip(row_indices, row_data):
                if col == i:
                    diagonal_val = val
                else:
                    sum_off_diag += val * x0[col]
            x0[i] = x0[i] + (omega / diagonal_val) * (b[i] - sum_off_diag - diagonal_val * x0[i])
            # make sure you are within the tolerance
        if np.linalg.norm(x0 - x_, ord=np.inf) < tol:
            converged = True
            break
    return x0, converged, (k + 1)



# Problem 6
def hot_plate(n, omega, tol=1e-8, maxiter=100, plot=False):
    """Generate the system Au = b and then solve it using sor().
    If show is True, visualize the solution with a heatmap.

    Parameters:
        n (int): Determines the size of A and b.
            A is (n^2, n^2) and b is one-dimensional with n^2 entries.
        omega (float in [0,1]): The relaxation factor.
        tol (float): The iteration tolerance.
        maxiter (int): The maximum number of iterations.
        plot (bool): Whether or not to visualize the solution.

    Returns:
        ((n^2,) ndarray): The 1-D solution vector u of the system Au = b.
        (bool): Whether or not Newton's method converged.
        (int): The number of computed iterations in SOR.
    """
    # create diagonals and offset to create B
    B = sparse.diags(diagonals=[[1], [-4], [1]], offsets=[-1, 0, 1], shape=(n, n))
    # create A as a sparse block diagonal of B
    A = sparse.block_diag([B] * n)
    # set the offset to the identity
    A.setdiag([1] * n * (n-1), n)
    A.setdiag([1] * n * (n-1), -n)
    # Set A as a csr matrix
    A = sparse.csr_matrix(A)
    # find the b vector
    s = np.zeros(n)
    s[0] = -100
    s[-1] = -100
    b = np.tile(s, n)
    # solve the system using problem 6
    sol = sor(A, b, omega, tol, maxiter)
    # plot if plot=True
    if plot == True:
        # plot using pcolormesh
        psol = sol[0].reshape((n, n))
        plt.pcolormesh(psol, cmap="coolwarm")
        plt.show()
    return sol




# Problem 7
def prob7():
    """Run hot_plate() with omega = 1, 1.05, 1.1, ..., 1.9, 1.95, tol=1e-2,
    and maxiter = 1000 with A and b generated with n=20. Plot the iterations
    computed as a function of omega.
    """
    # create the linspace for omega
    omega = np.linspace(1, 1.95, 20)
    iterations = []
    # run hot plate for each omega
    for o in omega:
        iterations.append(hot_plate(20, o, tol=1e-2, maxiter=1000, plot=False)[2])
    # plot
    plt.plot(omega, iterations)
    plt.show()
    # find the optimal omega
    opt = omega[np.argmin(iterations)]
    return opt

if __name__ == "__main__":
    prob7()