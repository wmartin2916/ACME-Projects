# profiling.py
"""Python Essentials: Profiling.
Will Martin
Section 2
3/25/2025
"""

# Note: for problems 1-4, you need only implement the second function listed.
# For example, you need to write max_path_fast(), but keep max_path() unchanged
# so you can do a before-and-after comparison.

import time
import numpy as np
from math import sqrt
from numba import jit
from matplotlib import pyplot as plt


# Problem 1
def max_path(filename="triangle.txt"):
    """Find the maximum vertical path in a triangle of values."""
    with open(filename, 'r') as infile:
        data = [[int(n) for n in line.split()]
                        for line in infile.readlines()]
    def path_sum(r, c, total):
        """Recursively compute the max sum of the path starting in row r
        and column c, given the current total.
        """
        total += data[r][c]
        if r == len(data) - 1:          # Base case.
            return total
        else:                           # Recursive case.
            return max(path_sum(r+1, c,   total),   # Next row, same column
                       path_sum(r+1, c+1, total))   # Next row, next column

    return path_sum(0, 0, 0)            # Start the recursion from the top.

def max_path_fast(filename="triangle_large.txt"):
    """Find the maximum vertical path in a triangle of values."""
    # open the data
    with open(filename, 'r') as infile:
        data = [[int(n) for n in line.split()] for line in infile.readlines()]
    # bottom up:
    for row in range(len(data) - 2, -1, -1):
        for col in range(len(data[row])):
            data[row][col] += max(data[row + 1][col], data[row + 1][col + 1])
    return data[0][0]

# Problem 2
def primes(N):
    """Compute the first N primes."""
    primes_list = []
    current = 2
    while len(primes_list) < N:
        isprime = True
        for i in range(2, current):     # Check for nontrivial divisors.
            if current % i == 0:
                isprime = False
        if isprime:
            primes_list.append(current)
        current += 1
    return primes_list

def primes_fast(N):
    """Compute the first N primes."""
    # initialize a list
    primes_list = []
    current = 2
    # iterate through the primes list
    while len(primes_list) < N:
        isprime = True
        # set a limit
        limit = int(sqrt(current)) + 1
        for i in range(2, limit):     # Check for nontrivial divisors.
            if current % i == 0:
                isprime = False
                # break once a divisor is found
                break
        if isprime:
            primes_list.append(current)
        current += 1
    return primes_list
        

# Problem 3
def nearest_column(A, x):
    """Find the index of the column of A that is closest to x.

    Parameters:
        A ((m,n) ndarray)
        x ((m, ) ndarray)

    Returns:
        (int): The index of the column of A that is closest in norm to x.
    """
    distances = []
    for j in range(A.shape[1]):
        distances.append(np.linalg.norm(A[:, j] - x))
    return np.argmin(distances)

def nearest_column_fast(A, x):
    """Find the index of the column of A that is closest in norm to x.
    Refrain from using any loops or list comprehensions.

    Parameters:
        A ((m,n) ndarray)
        x ((m, ) ndarray)

    Returns:
        (int): The index of the column of A that is closest in norm to x.
    """
    # use the same function as before but calculate distances without a for loop
    distances = np.linalg.norm(A - x[:, None], axis=0)
    return np.argmin(distances)


# Problem 4
def name_scores(filename="names.txt"):
    """Find the total of the name scores in the given file."""
    with open(filename, 'r') as infile:
        names = sorted(infile.read().replace('"', '').split(','))
    total = 0
    for i in range(len(names)):
        name_value = 0
        for j in range(len(names[i])):
            alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for k in range(len(alphabet)):
                if names[i][j] == alphabet[k]:
                    letter_value = k + 1
            name_value += letter_value
        total += (names.index(names[i]) + 1) * name_value
    return total

def name_scores_fast(filename='names.txt'):
    """Find the total of the name scores in the given file."""
    # open the names text
    with open(filename, 'r') as infile:
        names = sorted(infile.read().replace('"', '').split(','))
    # calculate the sum of the names without using a for loop
    return sum(
        i * sum(ord(char) - ord('A') + 1 for char in name)
        for i, name in enumerate(names, start=1)
    )


# Problem 5
def fibonacci():
    """Yield the terms of the Fibonacci sequence with F_1 = F_2 = 1."""
    # set the start points
    a = 1
    b = 1
    # loop
    while True:
        yield a
        a, b = b, a + b

def fibonacci_digits(N=1000):
    """Return the index of the first term in the Fibonacci sequence with
    N digits.

    Returns:
        (int): The index.
    """
    # call the previous function
    fib = fibonacci()
    # start the count
    count = 1
    # iterate through the terms
    for i in fib:
        # check number of digits
        if len(str(i)) >= N:
            return count
        count += 1


# Problem 6
def prime_sieve(N):
    """Yield all primes that are less than N."""
    # make sure N is larger than 2
    if N < 2:
        return
    # initialize the sieve
    sieve = [True] * N
    # update the sieve
    sieve[0] = sieve[1] = False
    # set the limit
    lim = int(N**.5) + 1
    # iterate through the limit
    for i in range(2, lim):
        if sieve[i]:
            for j in range(i*i, N, i):
                sieve[j] = False
    # yield the primes
    for i in range(2, N):
        if sieve[i]:
            yield i



# Problem 7
def matrix_power(A, n):
    """Compute A^n, the n-th power of the matrix A."""
    product = A.copy()
    temporary_array = np.empty_like(A[0])
    m = A.shape[0]
    for power in range(1, n):
        for i in range(m):
            for j in range(m):
                total = 0
                for k in range(m):
                    total += product[i, k] * A[k, j]
                temporary_array[j] = total
            product[i] = temporary_array
    return product

@jit(nopython=True)
def matrix_power_numba(A, n):
    """Compute A^n, the n-th power of the matrix A, with Numba optimization."""
    # initialize the product
    product = A.copy()
    # initialize an array
    temp = np.empty_like(A[0])
    # m
    m = A.shape[0]
    # iterate through n val
    for pow in range(1, n):
        # iterate through m
        for i in range(m):
            for j in range(m):
                # initialize 
                total = 0
                for k in range(m):
                    # update count
                    total += product[i, k] * A[k, j]
                temp[j] = total
            product[i] = temp
    return product


def prob7(n=10):
    """Time matrix_power(), matrix_power_numba(), and np.linalg.matrix_power()
    on square matrices of increasing size. Plot the times versus the size.
    """
    # create a 2x2
    small = np.random.random((2, 2))
    # run the numba
    matrix_power_numba(small, n)
    # define the matrix sizes:
    sizes = [2**i for i in range(1, 9)]
    # initialize the times lists
    py_time = []
    numba_time = []
    numpy_time = []
    # run the times and update the lists
    for m in sizes:
        # generate A:
        A = np.random.random((m, m))
        # time python
        start = time.perf_counter()
        matrix_power(A, n)
        end = time.perf_counter()
        py_time.append(end - start)
        # time numba
        start = time.perf_counter()
        matrix_power_numba(A, n)
        end = time.perf_counter()
        numba_time.append(end - start)
        #  time numpy
        start = time.perf_counter()
        np.linalg.matrix_power(A, n)
        end = time.perf_counter()
        numpy_time.append(end - start)
    # plot the times on a log plot with base 2
    plt.figure(figsize=(10, 6))
    plt.loglog(sizes, py_time, label="Python time", base=2)
    plt.loglog(sizes, numba_time, label="Numba time", base=2)
    plt.loglog(sizes, numpy_time, label="Numpy time", base=2)
    plt.xlabel("Matrix Size (m)")
    plt.ylabel("Time")
    plt.title(f"Time for n={n}")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    prob7(10)