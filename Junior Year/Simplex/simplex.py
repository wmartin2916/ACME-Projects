"""Volume 2: Simplex

Will Martin
3/6/2025
Section 2
"""

import numpy as np

# Problems 1-6
class SimplexSolver(object):
    """Class for solving the standard linear optimization problem

                        minimize        c^Tx
                        subject to      Ax <= b
                                         x >= 0
    via the Simplex algorithm.
    """
    # Problem 1
    def __init__(self, c, A, b):
        """Check for feasibility and initialize the dictionary.

        Parameters:
            c ((n,) ndarray): The coefficients of the objective function.
            A ((m,n) ndarray): The constraint coefficients matrix.
            b ((m,) ndarray): The constraint vector.

        Raises:
            ValueError: if the given system is infeasible at the origin.
        """
        # initialize the inputs as numpy arrays
        self.c = c
        self.A = A
        self.b = b
        # now, check feasibility at the origin:
        if np.any(self.b < 0):
            raise ValueError("Not feasible at the origin")
        # initialize the simplex dictionary
        self.dictionary = self._generatedictionary(self.c, self.A, self.b)
        m, n = A.shape
        self.m = m
        self.n = n
        self.basic = list(range(self.n, self.n + self.m))


        


    # Problem 2
    def _generatedictionary(self, c, A, b):
        """Generate the initial dictionary.

        Parameters:
            c ((n,) ndarray): The coefficients of the objective function.
            A ((m,n) ndarray): The constraint coefficients matrix.
            b ((m,) ndarray): The constraint vector.
        """
        m, n = A.shape
        # initialize the tableau
        dict = np.zeros((m + 1, 1 + n + m))
        # find A
        dict[:m, :n] = A
        # indentity
        dict[:m, n:n+m] = np.eye(m)
        # b vector
        dict[:m, -1] = b
        # c vector
        dict[m, :n] = c
        return dict


    # Problem 3a
    def _pivot_col(self):
        """Return the column index of the next pivot column.
        """
        nonbasic = sorted(set(range(self.n)) - set(self.basic))
        # decision variable columns computation:
        for i in nonbasic:
            if self.dictionary[self.m, i] < 0:
                return i
        # if none is found return current solution
        return None

    # Problem 3b
    def _pivot_row(self, index):
        """Determine the row index of the next pivot row using the ratio test
        (Bland's Rule).
        """
        # initialize pivot & ratio
        pivot_row = None
        min_ratio = np.inf
        # iteratre over all of the constraints
        for i in range(self.m):
            col = self.dictionary[i, index]
            # make sure coeff is positive
            if col > 0:
                # calculate the ratio without dividing by zero
                ratio = self.dictionary[i, -1] / col
                # apply bland's rule
                if ratio < min_ratio or (np.isclose(ratio, min_ratio) and (pivot_row is None or i < pivot_row)):
                    min_ratio = ratio
                    pivot_row = i
        # make sure a valid row exists:\
        if pivot_row is None:
            raise ValueError("No valid pivot row")
        return pivot_row

    # Problem 4
    def pivot(self):
        """Select the column and row to pivot on. Reduce the column to a
        negative elementary vector.
        """
        # intialize pivot column
        pivot_col = self._pivot_col()
        # check if exists
        if pivot_col is None:
            return
        # initialize pivot row
        pivot_row = self._pivot_row(pivot_col)
        if pivot_row is None:
            raise ValueError("Problem is unbounded")
        # pivot element
        elem = self.dictionary[pivot_row, pivot_col]
        # normalize
        self.dictionary[pivot_row, :] = self.dictionary[pivot_row, :] / elem
        # update rows and eliminate pivot column
        rows, _ = self.dictionary.shape
        for i in range(rows):
            if i != pivot_row:
                factor = self.dictionary[i, pivot_col]
                self.dictionary[i, :] = self.dictionary[i, :] - factor * self.dictionary[pivot_row, :]
        self.basic[pivot_row] = pivot_col


    # Problem 5
    def solve(self):
        """Solve the linear optimization problem.

        Returns:
            (float) The minimum value of the objective function.
            (dict): The basic variables and their values.
            (dict): The nonbasic variables and their values.
        """
        # repeat until there is no pivot column left:
        while True:
            pivot_col = self._pivot_col()
            if pivot_col is None:
                break
            self.pivot()
        # Find the right hand side of the dict
        value = -self.dictionary[self.m, -1]
        # initialize the basic variables dictionary
        basic = {}
        # iterate through and locate basic variables
        for i in range(self.m):
            basic[self.basic[i]] = self.dictionary[i, -1]
        # make a set to hold all of the variables
        variables = set(range(self.n + self.m))
        # find the nonbasic variables
        nonbasic = {j: 0.0 for j in variables - set(self.basic)}
        return value, basic, nonbasic
        

# Problem 6
def prob6(filename='productMix.npz'):
    """Solve the product mix problem for the data in 'productMix.npz'.

    Parameters:
        filename (str): the path to the data file.

    Returns:
        ((n,) ndarray): the number of units that should be produced for each product.
    """
    # load in the data
    data = np.load(filename)
    # assign variables
    A = data['A']
    p = data['p']
    m = data['m']
    d = data['d']
    # combine the constraints 
    A_constraints = np.vstack([A, np.eye(4)])
    B_constraints = np.hstack([m, d])
    # change from maximization to minimization
    c = -p
    # call the function from our class
    solved = SimplexSolver(c, A_constraints, B_constraints)
    opt, basic, nonbasic = solved.solve()
    # initialize x as a 4x4:
    x = np.zeros(4)
    # find the solution for the 4 variables:
    for index, val in basic.items():
        # check if it is a product variable
        if index < 4:
            x[index] = val
    return x

if __name__ == "__main__":
    print(prob6())
