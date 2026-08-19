# linear_transformations.py
"""Volume 1: Linear Transformations.
Will Martin
Section 2
10/9/24
"""

import time
import numpy as np
from random import random
from matplotlib import pyplot as plt

# Problem 1
def stretch(A, a, b):
    """Scale the points in A by a in the x direction and b in the
    y direction.

    Parameters:
        A ((2,n) ndarray): Array containing points in R2 stored as columns.
        a (float): scaling factor in the x direction.
        b (float): scaling factor in the y direction.
    Return:
        ((2,n) ndarray): Transformed matrix
    """
    S = np.array([[a, 0],[0,b]]) #Stretches the matrix by the desired a and b
    return S@A

def shear(A, a, b):
    """Slant the points in A by a in the x direction and b in the
    y direction.

    Parameters:
        A ((2,n) ndarray): Array containing points in R2 stored as columns.
        a (float): scaling factor in the x direction.
        b (float): scaling factor in the y direction.
    Return:
        ((2,n) ndarray): Transformed matrix
    """
    shear = np.array([[1,a],[b,1]]) # slants the matrix
    return shear@A

def reflect(A, a, b):
    """Reflect the points in A about the line that passes through the origin
    and the point (a,b).

    Parameters:
        A ((2,n) ndarray): Array containing points in R2 stored as columns.
        a (float): x-coordinate of a point on the reflecting line.
        b (float): y-coordinate of the same point on the reflecting line.
    Return:
        ((2,n) ndarray): Transformed matrix
    """
    #uses the reflection matrix and returns the product
    reflect = (1/(a**2+b**2)) * np.array([[a**2-b**2,2*a*b],[2*a*b, b**2-a**2]])
    return reflect@A

def rotate(A, theta):
    """Rotate the points in A about the origin by theta radians.

    Parameters:
        A ((2,n) ndarray): Array containing points in R2 stored as columns.
        theta (float): The rotation angle in radians.
    Return:
        ((2,n) ndarray): Transformed matrix
    """
    #uses the rotation matrix and returns the product
    rotate = np.array([[np.cos(theta), -np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    return rotate@A


# Problem 2
def solar_system(T, x_e, x_m, omega_e, omega_m):
    """Plot the trajectories of the earth and moon over the time interval [0,T]
    assuming the initial position of the earth is (x_e,0) and the initial
    position of the moon is (x_m,0).

    Parameters:
        T (float): The final time.
        x_e (float): The earth's initial x coordinate.
        x_m (float): The moon's initial x coordinate.
        omega_e (float): The earth's angular velocity.
        omega_m (float): The moon's angular velocity.
    """
    import numpy as np
import matplotlib.pyplot as plt

def solar_system(T, x_e, x_m, omega_e, omega_m):
    """
    Simulate and plot the trajectories of the Earth and Moon over a time interval [0, T].

    Parameters:
        T (float): The final time.
        x_e (float): The Earth's initial x-coordinate.
        x_m (float): The Moon's initial x-coordinate.
        omega_e (float): The Earth's angular velocity.
        omega_m (float): The Moon's angular velocity.
    
    Returns:
        pe_positions (ndarray): Array of Earth's positions at each time step.
        pm_positions (ndarray): Array of Moon's positions at each time step.
    """
    # Time interval
    time_vals = np.linspace(0, T, 500)

    # Initial positions of Earth and Moon
    earth_0 = np.array([x_e, 0])  # Earth starts at (x_e, 0)
    moon_0 = np.array([x_m, 0])  # Moon starts at (x_m, 0)

    #Store positions:
    earth_p = []
    moon_p = []

    # Compute positions at each time step
    for t in time_vals:
        # Earth's rotation matrix
        pe_t = rotate(earth_0, omega_e*t)  # Earth's position at time t

        # Moon's relative position to the Earth
        relative_position_moon = moon_0 - earth_0
        relative_position_rotated = rotate(moon_0, omega_m*t) 

        # Moon's absolute position at time t
        pm_t = pe_t + relative_position_rotated

        # Store positions
        earth_p.append(pe_t)
        moon_p.append(pm_t)

    # Plotting Earth's and Moon's trajectories
    plt.figure(figsize=(8, 8))
    plt.plot(earth_p[0], earth_p[1], label="Earth's Orbit")
    plt.plot(moon_p[0], moon_p[1], label="Moon's Orbit")
    plt.title('Orbits')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.axis('equal')
    plt.grid(True)
    plt.show()

    return earth_p, moon_p

print(solar_system(3*np.pi / 2, 10, 11, 1, 13))


def random_vector(n):
    return [random() for i in range(n)]

def random_matrix(n):
    return [[random() for j in range(n)] for i in range(n)]

def matrix_vector_product(A, x):
    m, n = len(A), len(x)
    return [sum([A[i][k] * x[k] for k in range(n)]) for i in range(m)]

def matrix_matrix_product(A, B):
    m, n, p = len(A), len(B), len(B[0])
    return [[sum([A[i][k] * B[k][j] for k in range(n)])
                                    for j in range(p)]
                                    for i in range(m)]

# Problem 3
def prob3():
    """Use time.time(), timeit.timeit(), or %timeit to time
    matrix_vector_product() and matrix-matrix-mult() with increasingly large
    inputs. Generate the inputs A, x, and B with random_matrix() and
    random_vector() (so each input will be nxn or nx1).
    Only time the multiplication functions, not the generating functions.

    Report your findings in a single figure with two subplots: one with matrix-
    vector times, and one with matrix-matrix times. Choose a domain for n so
    that your figure accurately describes the growth, but avoid values of n
    that lead to execution times of more than 1 minute.
    """
    vals = [10,50,100,200,300,400,500]
    mv_times = []
    mm_times = []

    for n in vals: #iterate through the list of values
        A = random_matrix(n) #creates the random matrices by calling the created functions
        B = random_matrix(n)
        x = random_vector(n)
        start = time.time() #clocks the start time
        matrix_vector_product(A,x) #runs the function
        mv_times.append(time.time() - start) #tracks the time in an array
        start2 = time.time() #clocks the second start time
        matrix_matrix_product(A,B) #runs the function
        mm_times.append(time.time()-start2) #tracks the time in an array
    
    #plots the times in a figure
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12,8))

    ax1.plot(vals, mv_times, marker='o')
    ax1.set_title('M-V product time')
    ax1.set_xlabel('Size')
    ax1.set_ylabel('Time')
    ax2.plot(vals, mm_times, marker='o')
    ax2.set_title('M-M product time')
    ax2.set_xlabel('Size')
    ax2.set_ylabel('Time')
    plt.tight_layout()
    plt.show()
    return mv_times, mm_times




# Problem 4
def prob4():
    """Time matrix_vector_product(), matrix_matrix_product(), and np.dot().

    Report your findings in a single figure with two subplots: one with all
    four sets of execution times on a regular linear scale, and one with all
    four sets of exections times on a log-log scale.
    """
    # Define problem sizes
    sizes = [10, 50, 100, 200, 300, 400, 500]
    vec_times = []
    mat_times = []

    for s in sizes:
        # Generate random matrices and vector
        mat_A = random_matrix(s)
        mat_B = random_matrix(s)
        vec_x = random_vector(s)
        
        # Time matrix-vector product
        start_vec = time.time()
        matrix_vector_product(mat_A, vec_x)
        vec_times.append(time.time() - start_vec)

        # Time matrix-matrix product
        start_mat = time.time()
        matrix_matrix_product(mat_A, mat_B)
        mat_times.append(time.time() - start_mat)

    # Plotting the results
    fig, (linear_ax, log_ax) = plt.subplots(1, 2, figsize=(14, 6))

    # Linear scale plot for matrix-vector and matrix-matrix products
    linear_ax.plot(sizes, vec_times, marker='o', label='Matrix-Vector')
    linear_ax.plot(sizes, mat_times, marker='o', label='Matrix-Matrix')
    linear_ax.set_title('Execution Time (Linear Scale)')
    linear_ax.set_xlabel('Size (n)')
    linear_ax.set_ylabel('Time (seconds)')
    linear_ax.legend()

    # Logarithmic scale plot for comparison
    log_ax.loglog(sizes, vec_times, base=2, lw=2, marker='o', label='Matrix-Vector')
    log_ax.loglog(sizes, mat_times, base=2, lw=2, marker='o', label='Matrix-Matrix')
    log_ax.set_title('Execution Time (Log Scale)')
    log_ax.set_xlabel('Size (n)')
    log_ax.set_ylabel('Time (seconds)')
    log_ax.legend()

    plt.tight_layout()
    plt.show()

