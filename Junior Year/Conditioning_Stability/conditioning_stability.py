# condition_stability.py
"""Volume 1: Conditioning and Stability.
Will Martin
Section 2
2/10/2025
"""

import numpy as np
import sympy as sy
from scipy import linalg as la
from matplotlib import pyplot as plt


# Problem 1
def matrix_cond(A):
    """Calculate the condition number of A with respect to the 2-norm."""
    # find the singular values using scipy
    sv = la.svdvals(A)
    # find the min and max svs
    max = np.max(sv)
    min = np.min(sv)
    print(min)
    # compute the condition number using the svs
    return np.inf if np.isclose(min, 0, atol=1e-6) else max / min


# Problem 2
def prob2():
    """Randomly perturb the coefficients of the Wilkinson polynomial by
    replacing each coefficient c_i with c_i*r_i, where r_i is drawn from a
    normal distribution centered at 1 with standard deviation 1e-10.
    Plot the roots of 100 such experiments in a single figure, along with the
    roots of the unperturbed polynomial w(x).

    Returns:
        (float) The average absolute condition number.
        (float) The average relative condition number.
    """
    w_roots = np.arange(1, 21)

    # Get the exact Wilkinson polynomial coefficients using SymPy.
    x, i = sy.symbols('x i')
    w = sy.poly_from_expr(sy.product(x-i, (i, 1, 20)))[0]
    w_coeffs = np.array(w.all_coeffs())
    # # of experiments:
    n = 100
    # initialize lists to append to
    abs_cn = []
    rel_cn = []
    # iterate through 100 times
    for _ in range(n):
        # purturbed coefficients:
        r = np.random.normal(1, 1e-10, size=w_coeffs.shape)
        perturbed = w_coeffs * r
        # perturbed roots
        p_roots = np.roots(perturbed)
        p_roots = np.sort_complex(p_roots)
        # plot perturbed roots
        plt.scatter(p_roots.real, p_roots.imag, color='black', label="Perturbed", s=1)
        # absolute condition number:
        delta_coeff = la.norm(perturbed - w_coeffs, ord=np.inf)
        delta_roots = la.norm(p_roots - w_roots, ord=np.inf)
        abs_cond = delta_roots / delta_coeff
        # find relative condition number:
        rel_cond = (abs_cond * la.norm(w_coeffs, ord=np.inf)) / la.norm(w_roots, ord=np.inf)
        # append to the lists:
        abs_cn.append(abs_cond)
        rel_cn.append(rel_cond)
    # plot experiments:
    plt.scatter(w_roots, np.zeros_like(w_roots), color='blue', marker='o', label="Original")
    plt.xlabel("Real Axis")
    plt.ylabel("Imaginary Axis")
    plt.title("Roots of 100 perturbed Wilkinson Polynomials")
    plt.show()
    # compute average condition numbers and return:
    avg_abs = np.mean(abs_cn)
    avg_rel = np.mean(rel_cn)
    return avg_abs, avg_rel


# Helper function
def reorder_eigvals(orig_eigvals, pert_eigvals):
    """Reorder the perturbed eigenvalues to be as close to the original eigenvalues as possible.
    
    Parameters:
        orig_eigvals ((n,) ndarray) - The eigenvalues of the unperturbed matrix A
        pert_eigvals ((n,) ndarray) - The eigenvalues of the perturbed matrix A+H
        
    Returns:
        ((n,) ndarray) - the reordered eigenvalues of the perturbed matrix
    """
    n = len(pert_eigvals)
    sort_order = np.zeros(n).astype(int)
    dists = np.abs(orig_eigvals - pert_eigvals.reshape(-1, 1))
    for _ in range(n):
        index = np.unravel_index(np.argmin(dists), dists.shape)
        sort_order[index[0]] = index[1]
        dists[index[0], :] = np.inf
        dists[:, index[1]] = np.inf
    return pert_eigvals[sort_order]

# Problem 3
def eig_cond(A):
    """Approximate the condition numbers of the eigenvalue problem at A.

    Parameters:
        A ((n,n) ndarray): A square matrix.

    Returns:
        (float) The absolute condition number of the eigenvalue problem at A.
        (float) The relative condition number of the eigenvalue problem at A.
    """
    # compute eigenvalues
    og_eig = la.eigvals(A)
    # find complex perturbation matrix
    reals = np.random.normal(0, 1e-10, A.shape)
    imags = np.random.normal(0, 1e-10, A.shape)
    H = reals + 1j * imags
    # find perturbed eigenvalues
    pert_eig = la.eigvals(A + H)
    pert_eig = reorder_eigvals(og_eig, pert_eig)
    # find abs condition number:
    delta_lambda = np.linalg.norm(pert_eig - og_eig, ord=2)
    delta_A = np.linalg.norm(H, ord=2)
    abs_cond = delta_lambda / delta_A
    # find relative condition number:
    rel_cond = (abs_cond * np.linalg.norm(A, ord=2)) / np.linalg.norm(og_eig, ord=2)
    return abs_cond, rel_cond



# Problem 4
def prob4(domain=[-100, 100, -100, 100], res=50):
    """Create a grid [x_min, x_max] x [y_min, y_max] with the given resolution. For each
    entry (x,y) in the grid, find the relative condition number of the
    eigenvalue problem, using the matrix   [[1, x], [y, 1]]  as the input.
    Use plt.pcolormesh() to plot the condition number over the entire grid.

    Parameters:
        domain ([x_min, x_max, y_min, y_max]):
        res (int): number of points along each edge of the grid.
    """
    # establish the domain
    xmin, xmax, ymin, ymax = domain
    x_vals = np.linspace(xmin, xmax, res)
    y_vals = np.linspace(ymin, ymax, res)
    cond_numbers = np.zeros((res, res))
    # iterate through the xvalues and yvalues
    for i, x in enumerate(x_vals):
        for j, y in enumerate(y_vals):
            # create the matrix
            A = np.array([[1, x], [y, 1]], dtype=np.float64)
            # run prob3() on A
            _, rel_cond = eig_cond(A)
            cond_numbers[j, i] = rel_cond
    # Plot the results
    plt.figure()
    plt.pcolormesh(x_vals, y_vals, cond_numbers, cmap='gray_r', shading='auto')
    plt.colorbar(label="Relative Condition Number")
    plt.show()



# Problem 5
def prob5(n):
    """Approximate the data from "stability_data.npy" on the interval [0,1]
    with a least squares polynomial of degree n. Solve the least squares
    problem using the normal equation and the QR decomposition, then compare
    the two solutions by plotting them together with the data. Return
    the mean squared error of both solutions, ||Ax-b||_2.

    Parameters:
        n (int): The degree of the polynomial to be used in the approximation.

    Returns:
        (float): The forward error using the normal equations.
        (float): The forward error using the QR decomposition.
    """
    # load in the data
    xk, yk = np.load("stability_data.npy").T
    # Create the matrix
    A = np.vander(xk, n + 1)
    # approach 1: solving normal equations:
    ATA = A.T @ A
    ATy = A.T @ yk
    coeffs_normal = la.inv(ATA) @ ATy # This gives the unstable solution
    # approach 2: Using QR decomposition
    Q, R = la.qr(A, mode='economic')
    coeffs_qr = la.solve_triangular(R, Q.T @ yk) # This gives the stable solution
    # create x_vals and find the polynomials:
    x_vals = np.linspace(min(xk), max(xk), 500)
    y_normal = np.polyval(coeffs_normal, x_vals)
    y_qr = np.polyval(coeffs_qr, x_vals)
    # find the forward errors
    actual_y = np.polyval(np.polyfit(xk, yk, n), x_vals)
    normal_error = np.linalg.norm(actual_y - y_normal, ord=2) / np.linalg.norm(actual_y, ord=2)
    qr_error = np.linalg.norm(actual_y - y_qr, ord=2) / np.linalg.norm(actual_y, ord=2)
    # plot the data and polynomials
    plt.figure()
    plt.scatter(xk, yk, color='black', label='data')
    plt.plot(x_vals, y_normal, color='red', label='Normal')
    plt.plot(x_vals, y_qr, color='blue', label='QR')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f"Polynomial Fitting of Degree {n}")
    plt.legend()
    plt.grid()
    plt.show()
    return normal_error, qr_error


# Problem 6
def prob6():
    """For n = 5, 10, ..., 50, compute the integral I(n) using SymPy (the
    true values) and the subfactorial formula (may or may not be correct).
    Plot the relative forward error of the subfactorial formula for each
    value of n. Use a log scale for the y-axis.
    """
    x = sy.symbols('x')
    n_vals = list(range(5, 51, 5))
    integral_results = []
    formula_results = []
    relative_errors = []
    for n in n_vals:
        # compute the integral using scipy
        integral = sy.integrate((x**n)*(sy.exp(x-1)), (x, 0, 1))
        integral = float(integral)
        integral_results.append(integral)
        # compute I(n) using the second equation
        subfactorial = sy.subfactorial(n)
        factorial = sy.factorial(n)
        i_n = ((-1)**n)*(subfactorial - (factorial/np.e))
        formula_results.append(i_n)
        # compute the forwards error:
        rel_error = abs((integral - float(i_n)) / integral)
        relative_errors.append(rel_error)

    plt.figure()
    plt.plot(n_vals, relative_errors, label='relative errors')
    plt.yscale('log')
    plt.xlabel('n')
    plt.ylabel('Forward Error')
    plt.show()



    




if __name__ == "__main__":
    # single = np.array([[1,2],[2,4]])
    # print(matrix_cond(single))
    print(prob2())
    # A = np.random.rand(5, 5)
    # print(eig_cond(A))
    # prob4()
    # prob5()
    # prob6()