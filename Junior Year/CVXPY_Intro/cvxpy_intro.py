# cvxpy_intro.py
"""Volume 2: Intro to CVXPY.
<Name>
<Class>
<Date>
"""

import numpy as np
import cvxpy as cp

def prob1():
    """Solve the following convex optimization problem:

    minimize        2x + y + 3z
    subject to      x  + 2y         <= 3
                         y   - 4z   <= 1
                    2x + 10y + 3z   >= 12
                    x               >= 0
                          y         >= 0
                                z   >= 0

    Returns (in order):
        The optimizer x (ndarray)
        The optimal value (float)
    """
    # define a cvxpy variable
    x = cp.Variable(3, nonneg=True)
    # define the function
    func = cp.Minimize(2*x[0] + x[1] + 3*x[2])
    # define the constraints
    constraints = [x[0] + 2*x[1] <= 3, x[1] - 4*x[2] <= 1, 2*x[0] + 10*x[1] + 3*x[2] >= 12]
    # solve the problem
    prob = cp.Problem(func, constraints)
    prob.solve()
    # find the optimizer
    x_star = x.value
    val = prob.value

    return x_star, val

# Problem 2
def l1Min(A, b):
    """Calculate the solution to the optimization problem

        minimize    ||x||_1
        subject to  Ax = b

    Parameters:
        A ((m,n) ndarray)
        b ((m, ) ndarray)

    Returns:
        The optimizer x (ndarray)
        The optimal value (float)
    """
    # dimensions of A
    m, n = A.shape
    # set up the cp variable
    x = cp.Variable(n)
    # define the function
    func = cp.Minimize(cp.norm1(x))
    # define the constraint
    constraints = [A @ x == b]
    # solve the problem
    prob = cp.Problem(func, constraints)
    prob.solve()
    
    return x.value, prob.value



# Problem 3
def prob3():
    """Solve the transportation problem by converting the last equality constraint
    into inequality constraints.

    Returns (in order):
        The optimizer x (ndarray)
        The optimal value (float)
    """
    # initialize the problem variables
    supply = np.array([7, 2, 4])
    demand = np.array([5, 8])
    # cost matrix:
    cost = np.array([[4, 9], [5, 7], [2, 8]])
    # dimensions
    m, n = cost.shape
    # define the cp variable
    x = cp.Variable((m, n), nonneg=True)
    # define the function
    func = cp.Minimize(cp.sum(cp.multiply(cost, x)))
    # define the constraints
    constraints = [cp.sum(x, axis=1) == supply, cp.sum(x, axis=0) == demand]
    # solve the problem
    prob = cp.Problem(func, constraints)
    prob.solve()
    # set the values
    x_star = x.value
    total_cost = prob.value

    return x_star, total_cost



# Problem 4
def prob4():
    """Find the minimizer and minimum of

    g(x,y,z) = (3/2)x^2 + 2xy + xz + 2y^2 + 2yz + (3/2)z^2 + 3x + z

    Returns (in order):
        The optimizer x (ndarray)
        The optimal value (float)
    """
    # define the cp variable
    v = cp.Variable(3)
    x, y, z = v[0], v[1], v[2]
    # define the function
    g = 1.5 * x**2 + 2*x*y + x*z + 2*y**2 + 2*y*z + 1.5*z**2 + 3*x + z
    # set the objective
    objective = cp.Minimize(g)
    # solve the problem
    prob = cp.Problem(objective)
    prob.solve()
    
    return v.value, prob.value


# Problem 5
def prob5(A, b):
    """Calculate the solution to the optimization problem
        minimize    ||Ax - b||_2
        subject to  ||x||_1 == 1
                    x >= 0
    Parameters:
        A ((m,n), ndarray)
        b ((m,), ndarray)
        
    Returns (in order):
        The optimizer x (ndarray)
        The optimal value (float)
    """
    # dimensions of A
    m, n = A.shape
    # define the variables
    x = cp.Variable(n, nonneg=True)
    # define the objective
    objective = cp.Minimize(cp.norm2(A @ x - b))
    # define the constraints
    constraints = [cp.sum(x) == 1]
    # solve the problem
    prob = cp.Problem(objective, constraints)
    prob.solve()

    return x.value, prob.value



# Problem 6
def prob6():
    """Solve the college student food problem. Read the data in the file 
    food.npy to create a convex optimization problem. The first column is 
    the price, second is the number of servings, and the rest contain
    nutritional information. Use cvxpy to find the minimizer and primal 
    objective.
    
    Returns (in order):
        The optimizer x (ndarray)
        The optimal value (float)
    """	 
    # load the data
    data = np.load('food.npy', allow_pickle=True)
    # unpack the data and assign the columns:
    foods = data[:, 0]
    price = data[:, 1].astype(float)
    servings = data[:, 2].astype(float)
    calories = data[:, 3].astype(float)
    fat = data[:, 4].astype(float)
    sugar = data[:, 5].astype(float)
    calcium = data[:, 6].astype(float)
    fiber = data[:, 7].astype(float)
    protein = data[:, 8].astype(float)
    # compute the cost per serving
    cost = price / servings
    # dimension
    n = len(foods)
    # define the cp variable
    x = cp.Variable(n, nonneg=True)
    # define the constraints
    constraints = [calories @ x <= 2000,
                   fat @ x <= 65,
                   sugar @ x <= 50,
                   calcium @ x >= 1000,
                   fiber @ x >= 25,
                   protein @ x >= 46]
    # define the objective
    objective = cp.Minimize(cost @ x)
    # solve the problem
    prob = cp.Problem(objective, constraints)
    prob.solve()

    return foods, x.value, prob.value
