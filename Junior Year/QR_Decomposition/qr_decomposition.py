# qr_decomposition.py
"""Volume 1: The QR Decomposition.
Will Martin
Section 2
10/30/2024
"""

import numpy as np
from scipy import linalg as la


# Problem 1
def qr_gram_schmidt(A):
    """Compute the reduced QR decomposition of A via Modified Gram-Schmidt.

    Parameters:
        A ((m,n) ndarray): A matrix of rank n.

    Returns:
        Q ((m,n) ndarray): An orthonormal matrix.
        R ((n,n) ndarray): An upper triangular matrix.
    """
    m, n = np.shape(A) #set the dimensions
    Q = np.copy(A) #create Q
    R = np.zeros((n, n)) #create R as nxn
    for i in range(n): #iterate through the values
        R[i,i] = la.norm(Q[:, i]) #normalize
        Q[:, i] = Q[:, i] / R[i,i] #normalize
        for j in range(i+1, n): #iterate through j values
            R[i,j] = (Q[:, j].T)@(Q[:, i])
            Q[:,j] = Q[:, j] - R[i,j]*Q[:, i]
    return Q, R #return finished matrices






# Problem 2
def abs_det(A):
    """Use the QR decomposition to efficiently compute the absolute value of
    the determinant of A.

    Parameters:
        A ((n,n) ndarray): A square matrix.

    Returns:
        (float) the absolute value of the determinant of A.
    """
    #Q, R = la.qr(A)
    #diag = np.diag(R)
    #return np.abs(np.prod(diag))
    return np.abs(np.prod(np.diag(la.qr(A)[1]))) #takes the determinant in one line using a lambda function






# Problem 3
def solve(A, b):
    """Use the QR decomposition to efficiently solve the system Ax = b.

    Parameters:
        A ((n,n) ndarray): An invertible matrix.
        b ((n, ) ndarray): A vector of length n.

    Returns:
        x ((n, ) ndarray): The solution to the system Ax = b.
    """
    n = len(b) #sets the dimension of the vector
    Q, R = la.qr(A) #uses the la package to find the qr decomposition
    y = Q.T@b #takes y as Q transpose mulitplied by b
    x = np.zeros(n) #initializes x
    for i in range(n-1, -1, -1): #iterates through i values
        sum = np.dot(R[i,i+1:], x[i+1:]) #finds the sum
        x[i] = (y[i] - sum) / R[i,i] #finds the solution for x
    return x


# Problem 4
def qr_householder(A):
    """Compute the full QR decomposition of A via Householder reflections.

    Parameters:
        A ((m,n) ndarray): A matrix of rank n.

    Returns:
        Q ((m,m) ndarray): An orthonormal matrix.
        R ((m,n) ndarray): An upper triangular matrix.
    """
    m,n = np.shape(A) #finds the dimensions of A
    R = np.copy(A) #initalizes R by copying A
    Q = np.eye(m) #initalizes Q as an mxm identity matrix
    for k in range(n): #iterates through k values
        u = np.copy(R[k:,k]) #creates the u vector
        sign_u0 = np.sign(u[0]) if u[0] != 0 else 1 #finds the sign of u[0]
        norm_u = la.norm(u) #normalizes u
        u[0] = u[0] + (sign_u0)*(norm_u) #assigns the first entry of u
        u = u/(la.norm(u)) #normalizes u
        R[k:,k:] = R[k:,k:] - 2*np.outer(u,(u.T@R[k:,k:])) #reflection to R
        Q[k:,:] = Q[k:,:] - 2*np.outer(u,(u.T@Q[k:,:])) #reflection to Q
    return Q.T, R



# Problem 5
def hessenberg(A):
    """Compute the Hessenberg form H of A, along with the orthonormal matrix Q
    such that A = QHQ^T.

    Parameters:
        A ((n,n) ndarray): An invertible matrix.

    Returns:
        H ((n,n) ndarray): The upper Hessenberg form of A.
        Q ((n,n) ndarray): An orthonormal matrix.
    """
    m, n = np.shape(A) #finds the dimensions of A
    H = np.copy(A).astype(float) #initializes H
    Q = np.eye(m) #initializes Q
    for k in range(n-2): #iterates through k values
        u = np.copy(H[k+1:,k]) #initializes u
        sign_u0 = lambda x: 1 if x >= 0 else -1 #finds the sign of u[0]
        u[0] += (sign_u0(u[0]))*(la.norm(u)) #assigns the first entry in u
        u = u/la.norm(u) #normalizes u
        H[k+1:,k:] -= 2*np.outer(u, (u.T@H[k+1:,k:])) #applies Qk to H
        H[:,k+1:] -= 2*np.outer((H[:,k+1:]@u), u.T) #applies Qk transpose to H
        Q[k+1:] -= 2*np.outer(u, (u.T@Q[k+1:])) #applies Qk to Q
    return H, Q.T
