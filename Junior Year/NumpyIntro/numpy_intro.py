# numpy_intro.py
"""Python Essentials: Intro to NumPy.
Will Martin
Section 2
9/17/24
"""

import numpy as np


def prob1():
    """ Define the matrices A and B as arrays. Return the matrix product AB. """
    A = np.array([[3,-1,4],[1,5,-9]])           #creates matrices A and B
    B = np.array([[2,6,-5,3],[5,-8,9,7],[9,-3,-2,-3]])
    return A@B              #returns the matrix product of A and B


def prob2():
    """ Define the matrix A as an array. Return the matrix -A^3 + 9A^2 - 15A. """
    A = np.array([[3,1,4],[1,5,9],[-5,3,1]])            #creates a matrix A
    return -1*(A@A@A)+9*(A@A)-15*(A)                    # cubes -A, adds 9A squared, subtracts 15A.


def prob3():
    """ Define the matrices A and B as arrays using the functions presented in
    this section of the manual (not np.array()). Calculate the matrix product ABA,
    change its data type to np.int64, and return it.
    """
    ones = np.ones((7,7))       #creates a 7x matrix of 1s
    A = np.triu(ones)           #returns only the upper triangle of ones
    neg_ones = -1*(np.ones((7,7)))  #multiplies by 7x7 matrix of ones by -1
    B = np.tril(neg_ones)           #returns only the bottom triangle of -1s
    B[B == 0] = 5                   #assigns all 0s to 5
    D = A@B@A                       # product of ABA
    return D.astype(np.int64)       #turns D into integers


def prob4(A):
    """ Make a copy of 'A' and use fancy indexing to set all negative entries of
    the copy to 0. Return the resulting array.

    Example:
        >>> A = np.array([-3,-1,3])
        >>> prob4(A)
        array([0, 0, 3])
    """
    copy = np.copy(A)       #creates a copy of A
    copy[copy < 0] = 0      #sets negative numbers to 0 
    return copy


def prob5():
    """ Define the matrices A, B, and C as arrays. Use NumPy's stacking functions
    to create and return the block matrix:
                                | 0 A^T I |
                                | A  0  0 |
                                | B  0  C |
    where I is the 3x3 identity matrix and each 0 is a matrix of all zeros
    of the appropriate size.
    """
    A = np.array([[0,2,4],[1,3,5]])     #initializes the matrices
    B = np.tril(3*np.ones((3,3)))
    C = -2*(np.eye(3))
    I = np.eye(3)                       #creates a 3x3 Identity matrix
    top = np.hstack((np.zeros((3,3)),A.T,I))        #stacks the top matrices horizontally
    middle = np.hstack((A, np.zeros((2,3)), np.zeros((2,2)))) #stacks the middle matrices horizontally
    bottom = np.hstack((B, np.zeros((3,2)), C)) #stacks the bottom matrices horizontally
    block = np.vstack((top,middle,bottom)) #stacks these horizontal stacks vertically to form a block matrix
    return block.astype(np.int64)       #changes the block floats to integers



def prob6(A):
    """ Divide each row of 'A' by the row sum and return the resulting array.
    Use array broadcasting and the axis argument instead of a loop.

    Example:
        >>> A = np.array([[1,1,0],[0,1,0],[1,1,1]])
        >>> prob6(A)
        array([[ 0.5       ,  0.5       ,  0.        ],
               [ 0.        ,  1.        ,  0.        ],
               [ 0.33333333,  0.33333333,  0.33333333]])
    """
    sums = A.sum(axis = 1)      #finds the sum of each row
    new = A / sums.reshape(-1,1)#changes the shape so the rows line up, then divides each row of A by the sum
    return new
    



def prob7():
    """ Given the array stored in grid.npy, return the greatest product of four
    adjacent numbers in the same direction (up, down, left, right, or
    diagonally) in the grid. Use slicing, as specified in the manual.
    """
    grid = np.load("grid.npy")              #loads the grid from the external file
    h = np.max(grid[:, :-3] * grid[:, 1:-2] * grid[:, 2:-1] * grid[:, 3:])  #calculates the max of the horizontal 4 adjacent products by array slicing
    v = np.max(grid[:-3, :] * grid[1:-2, :] * grid[2:-1, :] * grid[3:, :])  #calculates the max of the vertical 4 adjacent products by array slicing
    ld = np.max(grid[:-3, :-3] * grid[1:-2, 1:-2] * grid[2:-1 ,2:-1] * grid[3:, 3:]) #calculates the max of the left diagonal products by slicing arrays 
    rd = np.max(grid[3:, :-3] * grid[2:-1, 1:-2] * grid[1:-2, 2:-1] * grid[:-3, 3:])    #calculates the max of the right diagonal products by slicing the arrays
    return max(h,v,ld,rd) #returns the max of the 4 values, giving the max of the possible 4 adjacent products.