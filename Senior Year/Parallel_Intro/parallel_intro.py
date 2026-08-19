# iPyParallel - Intro to Parallel Programming

from time import perf_counter
import time
import numpy as np
from ipyparallel import Client
from matplotlib import pyplot as plt

# Problem 1
def prob1(blocking=True, closing=True):
    """
    Write a function that initializes a Client object, creates a Direct
    View with all available engines, and imports scipy.sparse as sparse on
    all engines. Return the DirectView.
    """
    # Initialize objects
    client = Client()
    dview = client[:]
    # import scipy.sparse
    dview.execute("import scipy.sparse as sparse")
    dview.block = blocking
    if closing:
        client.close()
        return dview
    else:
        return dview, client

# Problem 2
def prob2(n=1000000):
    """
    Write a function that accepts an integer n.
    Instruct each engine to make n draws from the standard normal
    distribution, then hand back the mean, minimum, and maximum draws
    to the client. Return the results in three lists.
    
    Parameters:
        n (int): number of draws to make
        
    Returns:
        means (list of float): the mean draws of each engine
        mins (list of float): the minimum draws of each engine
        maxs (list of float): the maximum draws of each engine.
    """
    # Initalize using prob1
    dview, client = prob1(blocking=True, closing=False)
    # Import numpy and draw from standard normal
    dview.execute("import numpy as np")
    dview.execute(f"x = np.random.randn({n})")
    # Get means mins and maxs
    means = dview.pull("x.mean()")
    mins = dview.pull("x.min()")
    maxs = dview.pull("x.max()")
    client.close()
    return means, mins, maxs

# Problem 3
def prob3():
    """
    Time the process from the previous problem in parallel and serially for
    n = 1000000, 5000000, 10000000, and 15000000. To time in parallel, use
    your function from problem 2 . To time the process serially, run the drawing
    function in a for loop N times, where N is the number of engines on your machine.
    Plot the execution times against n.
    """
    # Initialize paramters
    ns = [1000000, 5000000, 10000000, 15000000]
    time1 = []
    time2 = []
    N = len(prob1().targets)
    # Time the parallel computing process
    for n in ns:
        start = time.time()
        prob2(n)
        time1.append(time.time() - start)
        # Time without parallel computing
        start = time.time()
        for _ in range(N):
            x = np.random.randn(n)
            mu = x.mean()
            mini = x.min()
            maxi = x.max()
        time2.append(time.time() - start)
    # Plot computation times
    plt.plot(ns, time1, label='Parallel Computing')
    plt.plot(ns, time2, label='Serial Computing')
    plt.xlabel('n')
    plt.ylabel('Time')
    plt.legend()
    plt.savefig('computing_time.png')


# Problem 4
def parallel_trapezoid_rule(f, a, b, n=200):
    """
    Write a function that accepts a function handle, f, bounds of integration,
    a and b, and a number of points to use, n. Split the interval of
    integration among all available processors and use the trapezoidal
    rule to numerically evaluate the integral over the interval [a,b].

    Parameters:
        f (function handle): the function to evaluate
        a (float): the lower bound of integration
        b (float): the upper bound of integration
        n (int): the number of points to use; defaults to 200
    Returns:
        value (float): the approximate integral calculated by the
            trapezoidal rule
    """
    # Set up using problem 1
    dview, client = prob1(blocking=True, closing=False)
    dview.execute("import numpy as np")
    # Calculate step size
    h = (b - a) / n
    # Set up domain
    pts = np.linspace(a, b, n)
    # Give the points to the engines
    dview.scatter('nums', pts)
    # Send function and stepsize
    dview['func'] = f
    dview['h'] = h
    # Run the trapezoid rule
    dview.execute("c = .5*h*(2*np.sum(func(nums[1:-1])) + func(nums[0]) + func(nums[-1]))")
    total_ars = dview['c']
    client.close()
    return np.sum(total_ars)

if __name__ == "__main__":
    f = lambda x: x**2
    a = 0
    b = 1
    print(parallel_trapezoid_rule(f, a, b, n=1000))

