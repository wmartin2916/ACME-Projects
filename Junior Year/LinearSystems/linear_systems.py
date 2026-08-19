# linear_systems.py
"""Volume 1: Linear Systems.
Will Martin
Section 2
10/9/24
"""

import numpy as np
from time import perf_counter as time
from scipy import sparse
from scipy import linalg as la
from scipy.sparse import linalg as spla
from matplotlib import pyplot as plt


# Problem 1
def ref(A):
    """Reduce the square matrix A to REF. You may assume that A is invertible
    and that a 0 will never appear on the main diagonal. Avoid operating on
    entries that you know will be 0 before and after a row operation.

    Parameters:
        A ((n,n) ndarray): The square invertible matrix to be reduced.

    Returns:
        ((n,n) ndarray): The REF of A.
    """
    n = len(A) #set the n
    A = A.astype(float) #make sure there is no integer division

    for i in range(n-1): #iterate through the matrix
        for j in range(i+1, n):
            if A[j,i] != 0: #only perform on nonzero elements
                A[j, i:] -= (A[j,i] / A[i,i]) * A[i, i:] #reduce
    return A



# Problem 2
def lu(A):
    """Compute the LU decomposition of the square matrix A. You may
    assume that the decomposition exists and requires no row swaps.

    Parameters:
        A ((n,n) ndarray): The matrix to decompose.

    Returns:
        L ((n,n) ndarray): The lower-triangular part of the decomposition.
        U ((n,n) ndarray): The upper-triangular part of the decomposition.
    """
    m, n = A.shape #stores the shape of the matrix A
    U = np.copy(A).astype(float) #sets U to a copy of A
    L = np.eye(m) # Initializes L as an mxm I
    for j in range(n): #iterate through the matrices
        for i in range(j+1, m):
            L[i,j] = U[i,j] / U[j,j] #manipulate the values of L
            U[i,j:] = U[i,j:] - L[i,j]*U[j,j:]#manipulate the values of U
    return L, U





# Problem 3
def solve(A, b):
    """Use the LU decomposition and back substitution to solve the linear
    system Ax = b. You may again assume that no row swaps are required.

    Parameters:
        A ((n,n) ndarray)
        b ((n,) ndarray)

    Returns:
        x ((n,) ndarray): The solution to the linear system.
    """
    n = len(b)
    L, U = lu(A)
    #forward substitution for Ly = b
    y = np.zeros(n)
    y[0] = b[0]
    for i in range(1, n):
        y[i] = b[i] - np.dot(L[i,:i], y[:i])
    #back substituion for Ux = y
    x = np.zeros(n)
    x[n-1] = y[n-1] / U[n-1,n-1]
    for i in range(n-2, -1, -1):
        x[i] = (y[i]- np.dot(U[i,i+1:], x[i+1:]))/ U[i,i]

    return x
    


# Problem 4
def prob4():
    """Time different scipy.linalg functions for solving square linear systems.

    For various values of n, generate a random nxn matrix A and a random
    n-vector b using np.random.random(). Time how long it takes to solve the
    system Ax = b with each of the following approaches:

        1. Invert A with la.inv() and left-multiply the inverse to b.
        2. Use la.solve().
        3. Use la.lu_factor() and la.lu_solve() to solve the system with the
            LU decomposition.
        4. Use la.lu_factor() and la.lu_solve(), but only time la.lu_solve()
            (not the time it takes to do the factorization).

    Plot the system size n versus the execution times. Use log scales if
    needed.
    """
    n_vals = list(range(1,10)) #test for n values 1-10
    results = { #initialize a dictionary
        'inverse': [],
        'solve': [],
        'lu_total': [],
        'lu_solve_only': [],
    }
    for n in n_vals:#iterate through n values
        inv_t = [] #initialize lists of times
        solve_t = []
        lu_total_t = []
        lu_solve_t = []
        #Inverse
        A = np.random.random((n,n))
        b = np.random.random(n)
        s = time.perf_counter()
        x = la.inv(A)@b
        inv_t.append(time.perf_counter()-s)
        #Solve
        s = time.perf_counter()
        x = la.solve(A,b)
        solve_t.append(time.perf_counter()-s)
        #LU Decomp
        s = time.perf_counter()
        lu, piv = la.lu_factor(A)
        x = la.lu_solve((lu,piv),b)
        lu_total_t.append(time.perf_counter()-s)
        #LU Solve only
        lu, piv = la.lu_factor(A)
        s = time.perf_counter()
        x = la.lu_solve((lu,piv),b)
        lu_solve_t.append(time.perf_counter() -s)
        #append the time averages to the dictionary
        results['inverse'].append(np.mean(inv_t))
        results['solve'].append(np.mean(solve_t))
        results['lu_total'].append(np.mean(lu_total_t))
        results['lu_solve_only'].append(np.mean(lu_solve_t))
    
    return results

def plot_times(n_vals, results): #plot the values
    plt.figure(figsize=(10, 6))
    plt.loglog(n_vals, results['inverse'], 'o-', label='Matrix Inverse')
    plt.loglog(n_vals, results['solve'], 's-', label='Direct Solve')
    plt.loglog(n_vals, results['lu_total'], '^-', label='LU (Total)')
    plt.loglog(n_vals, results['lu_solve_only'], 'v-', label='LU (Solve Only)')

    plt.grid(True)
    plt.xlabel('Matrix Size (n)')
    plt.ylabel('Time (seconds)')
    plt.title('Performance Comparison of Linear System Solvers')
    plt.legend()
    plt.tight_layout()

    return plt.gcf()



# Problem 5
def prob5(n):
    """Let I be the n × n identity matrix, and define
                    [B I        ]        [-4  1            ]
                    [I B I      ]        [ 1 -4  1         ]
                A = [  I . .    ]    B = [    1  .  .      ],
                    [      . . I]        [          .  .  1]
                    [        I B]        [             1 -4]
    where A is (n**2,n**2) and each block B is (n,n).
    Construct and returns A as a sparse matrix.

    Parameters:
        n (int): Dimensions of the sparse matrix B.

    Returns:
        A ((n**2,n**2) SciPy sparse matrix)
    """
    diag = [-1 * np.ones(n-1), 4 * np.ones(n), -1 * np.ones(n-1)] #create the diagonalize
    B = spla.diags(diag, [-1,0,1], shape=(n, n)) #assign B
    # create an nxn identity matrix
    I_n = spla.eye(n)
    #Assign A
    A = spla.kron(spla.eye(n), B) + spla.kron(spla.daig([-1,1],[-1,1], shape=(n.n)), -I_n)
    return A


# Problem 6
def prob6():
    """Time regular and sparse linear system solvers.

    For various values of n, generate the (n**2,n**2) matrix A described of
    prob5() and vector b of length n**2. Time how long it takes to solve the
    system Ax = b with each of the following approaches:

        1. Convert A to CSR format and use scipy.sparse.linalg.spsolve()
        2. Convert A to a NumPy array and use scipy.linalg.solve().

    In each experiment, only time how long it takes to solve the system (not
    how long it takes to convert A to the appropriate format). Plot the system
    size n**2 versus the execution times. As always, use log scales where
    appropriate and use a legend to label each line.
    """
    n_vals = list(range(1,10)) #create n values 1-10
    sizes = [] #initialize lists
    sparse_times = []
    dense_times = []
    for n in n_vals: #iterate through n values
        diag = [-1 * np.ones(n-1), 4 * np.ones(n), -1 * np.ones(n-1)]
        B = spla.diags(diag, [-1,0,1], shape=(n,n))
        I_n = spla.eye(n) #create an nxn identity
        #calculate the sparse matrices
        A_sparse = spla.kron(spla.eye(n), B) + spla.kron(spla.diags([-1,1],[-1,1], shape=(n,n)), -I_n)

        A_sparse_csr = A_sparse.tocsr()

        A_dense = A_sparse.toarray()

        b = np.random.rand(n**2)

        size = n**2
        sizes.append(size)

        start_time = time.time()
        la.solve(A_dense, b)
        dense_times.append(time.time() - start_time)
    #plot the figure
    plt.figure(figsize=())
    plt.plot(sizes, sparse_times, label="Sparse Solver (spla.spsolve)", marker='o', color='b')
    plt.plot(sizes, dense_times, label="Dense Solver (la.solve)", marker='o', color='r')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('System Size (n^2)')
    plt.ylabel('Time (seconds)')
    plt.title('Sparse vs Dense Linear System Solver Timings')
    plt.legend()
    plt.grid(True)
    plt.show()

