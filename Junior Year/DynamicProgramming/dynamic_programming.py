# dynamic_programming.py
"""Volume 2: Dynamic Programming.
Will Martin
Section 2
4/10/2025
"""

import numpy as np
from matplotlib import pyplot as plt


def calc_stopping(N):
    """Calculate the optimal stopping time and expected value for the
    marriage problem.

    Parameters:
        N (int): The number of candidates.

    Returns:
        (float): The maximum expected value of choosing the best candidate.
        (int): The index of the maximum expected value.
    """
    # Base case:
    if N == 1:
        return 1.0, 0
    # initialize expected value list
    exp_val = [0.0] * N
    exp_val[0] = 1.0 / N
    # iterate through N + 1 times
    for t in range(2, N + 1):
        # initialize a count
        total = 0.0
        # iterate
        for k in range(t, N + 1):
            total += (t - 1) / (k - 1)
            # adjust index and divide by N for probability
        exp_val[t - 1] = total / N
    # find the max val
    maximum = max(exp_val)
    # find the index
    stop_point = exp_val.index(maximum)
    return maximum, stop_point
    

# Problem 2
def graph_stopping_times(M):
    """Graph the optimal stopping percentage of candidates to interview and
    the maximum probability against M.

    Parameters:
        M (int): The maximum number of candidates.

    Returns:
        (float): The optimal stopping percent of candidates for M.
    """
    # initialize n values
    vals = list(range(1, M + 1))
    # initialize lists
    stop = []
    max_probabilities = []
    # iterate through values
    for v in vals:
        # set optimal values
        opt_val, opt_i = calc_stopping(v)
        # ratio
        fraction = opt_i / M
        # append to the lists
        max_probabilities.append(fraction)
        stop.append(opt_val)
    # plot
    plt.figure(figsize=(10, 6))
    plt.plot(vals, stop, label="Optimal Stopping Percentage")
    plt.plot(vals, max_probabilities, label="Maximum Probability")
    plt.xlabel("Number of Candidates (M)")
    plt.ylabel("Value")
    plt.title("Optimal Stopping Percentage and Maximum Probability vs. M")
    plt.legend()
    plt.grid(True)
    plt.show()
    frac = stop[-1]
    return frac



# Problem 3
def get_consumption(N, u=lambda x: np.sqrt(x)):
    """Create the consumption matrix for the given parameters.

    Parameters:
        N (int): Number of pieces given, where each piece of cake is the
            same size.
        u (function): Utility function.

    Returns:
        C ((N+1,N+1) ndarray): The consumption matrix.
    """
    # initialize w
    w = np.linspace(0, 1, N + 1)
    # initialize consumption matrix:
    c = np.zeros((N+1, N+1))
    # iterate through rows
    for i in range(N+1):
        #iterate through cols
        for j in range(N+1):
            # calculate the utility:
            if w[j] <= w[i]:
                # consumption = difference between states
                con = w[i] - w[j]
                # use given utility
                c[i, j] = u(con)
    return c


# Problems 4-6
def eat_cake(T, N, B, u=lambda x: np.sqrt(x)):
    """Create the value and policy matrices for the given parameters.

    Parameters:
        T (int): Time at which to end (T+1 intervals).
        N (int): Number of pieces given, where each piece of cake is the
            same size.
        B (float): Discount factor, where 0 < B < 1.
        u (function): Utility function.

    Returns:
        A ((N+1,T+1) ndarray): The matrix where the (ij)th entry is the
            value of having w_i cake at time j.
        P ((N+1,T+1) ndarray): The matrix where the (ij)th entry is the
            number of pieces to consume given i pieces at time j.
    """
    # set up the policy matrix
    P = np.zeros((N + 1, T + 1), dtype=float)
    # set up the value matrix
    A = np.zeros((N + 1, T + 1))
    # iterate through and consume the what is leftover
    for i in range(N + 1):
        A[i, T] = u(i / N)
        P[i, T] = i / N
    # iterate through backwards:
    for j in range(T - 1, -1, -1):
        for k in range(N + 1):
            c = np.arange(k + 1)
            # set the values based on utility
            vals = u(c / N) + B * A[i - c, j + 1]
            # find the optimal c
            opt_c = np.argmax(vals)
            # find the optimal value
            opt_val = vals[opt_c]
            # plug into matrices
            A[k, j] = opt_val
            P[k, j] = opt_c / N
    return A, P


# Problem 7
def find_policy(T, N, B, u=np.sqrt):
    """Find the most optimal route to take assuming that we start with all of
    the pieces.

    Parameters:
        T (int): Time at which to end (T+1 intervals).
        N (int): Number of pieces given, where each piece of cake is the
            same size.
        B (float): Discount factor, where 0 < B < 1.
        u (function): Utility function.

    Returns:
        ((T+1,) ndarray): The matrix describing the optimal percentage to
            consume at each time.
    """
    # use our previous function to set value and policy matrix
    A, P = eat_cake(T, N, B, u)
    # record consumption
    policy = np.zeros(T + 1)
    # number of slices remaining
    n = N
    # iterate through
    for i in range(T + 1):
        # pick slice to consume
        c = P[n, i]
        # set the fraction
        policy[i] = c / N
        # update the slices remaining
        i -= c
    return policy

if __name__ == "__main__":
    graph_stopping_times(10)