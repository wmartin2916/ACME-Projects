# matplotlib_intro.py
"""Python Essentials: Intro to Matplotlib.
Will
Martin
9/26/2024
"""

import numpy as np
from matplotlib import pyplot as plt

# Problem 1
def var_of_means(n):
    """ Create an (n x n) array of values randomly sampled from the standard
    normal distribution. Compute the mean of each row of the array. Return the
    variance of these means.

    Parameters:
        n (int): The number of rows and columns in the matrix.

    Returns:
        (float) The variance of the means of each row.
    """
    norm = np.random.normal(size=(n,n))
    rows = np.mean(norm, axis =1)
    return np.var(rows)
    
    


def prob1():
    """ Create an array of the results of var_of_means() with inputs
    n = 100, 200, ..., 1000. Plot and show the resulting array.
    """
    n_val = np.arange(100, 1001, 100)
    results = [var_of_means(n) for n in n_val]
    plt.plot(results)
    plt.show()
    


# Problem 2
def prob2():
    """ Plot the functions sin(x), cos(x), and arctan(x) on the domain
    [-2pi, 2pi]. Make sure the domain is refined enough to produce a figure
    with good resolution.
    """
    x = np.linspace(-2*np.pi,2*np.pi,100)
    sin = np.sin(x)
    cos = np.cos(x)
    a_tan = np.arctan(x)
    plt.plot(x, sin)
    plt.plot(x, cos)
    plt.plot(x, a_tan)
    plt.show()



# Problem 3
def prob3():
    """ Plot the curve f(x) = 1/(x-1) on the domain [-2,6].
        1. Split the domain so that the curve looks discontinuous.
        2. Plot both curves with a thick, dashed magenta line.
        3. Set the range of the x-axis to [-2,6] and the range of the
           y-axis to [-6,6].
    """
    x1 = np.linspace(-2, 1, 100)
    x2 = np.linspace(1,6)
    f1 = 1/(x1-1)
    f2 = 1/(x2-1)
    plt.plot(x1, f1, 'magenta', linewidth = 4, linestyle = '--')
    plt.plot(x2, f2, 'magenta', linewidth = 4, linestyle = '--')
    plt.xlim(-2,6)
    plt.ylim(-6,6)
    plt.show()





# Problem 4
def prob4():
    """ Plot the functions sin(x), sin(2x), 2sin(x), and 2sin(2x) on the
    domain [0, 2pi], each in a separate subplot of a single figure.
        1. Arrange the plots in a 2 x 2 grid of subplots.
        2. Set the limits of each subplot to [0, 2pi]x[-2, 2].
        3. Give each subplot an appropriate title.
        4. Give the overall figure a title.
        5. Use the following line colors and styles.
              sin(x): green solid line.
             sin(2x): red dashed line.
             2sin(x): blue dashed line.
            2sin(2x): magenta dotted line.
    """
    fig, axes = plt.subplots(2, 2)
    x = np.linspace(0, 2*np.pi, 1000)
    #Top left sin(x):
    ax1 = plt.subplot(221)
    ax1.plot(x, np.sin(x), color='green', linestyle='-')
    plt.title('sin(x)', fontsize = 10)

    #Top right sin(2x):
    ax2 = plt.subplot(222)
    ax2.plot(x, np.sin(2*x), color = 'red', linestyle = '--')
    plt.title('sin(2x)', fontsize = 10)

    #Bottom left 2sin(x):
    ax3 = plt.subplot(223)
    ax3.plot(x, 2*np.sin(x), color = 'blue', linestyle = '-')
    plt.title('2sin(x)', fontsize = 10)

    #Bottom right 2sin(2x):
    ax4 = plt.subplot(224)
    ax4.plot(x, 2*np.sin(2*x), color = 'magenta', linestyle = ':')
    plt.title('2sin(2x)', fontsize = 10)

    #Title the figure:
    fig.suptitle('Sin Functions', fontsize = 16)
    #plt.tight_layout()
    plt.show()





# Problem 5
def prob5():
    """ Visualize the data in FARS.npy. Use np.load() to load the data, then
    create a single figure with two subplots:
        1. A scatter plot of longitudes against latitudes. Because of the
            large number of data points, use black pixel markers (use "k,"
            as the third argument to plt.plot()). Label both axes.
        2. A histogram of the hours of the day, with one bin per hour.
            Label and set the limits of the x-axis.
    """
    #Read in the data from the FARS file
    data = np.load('FARS.npy')
    hrs = data[:, 0]
    long = data[:, 1]
    lat = data[:, 2]

    #Create the subplot figure
    fig, axes = plt.subplots(1, 2)

    #Create the Scatterplot:
    ax1 = plt.subplot(121)
    ax1.plot(long, lat, 'k,')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Crash Locations')
    plt.axis("equal")

    #Create the Histogram:
    ax2 = plt.sublot(122)
    ax2.hist(hrs, bins = 24, range=(0,24))
    plt.xlabel('Hour')
    plt.ylabel('Number of Crashes')
    plt.title('Crashes by Hour')

    #Display the Plot
    plt.show()



# Problem 6
def prob6():
    """ Plot the function g(x,y) = sin(x)sin(y)/xy on the domain
    [-2pi, 2pi]x[-2pi, 2pi].
        1. Create 2 subplots: one with a heat map of g, and one with a contour
            map of g. Choose an appropriate number of level curves, or specify
            the curves yourself.
        2. Set the limits of each subplot to [-2pi, 2pi]x[-2pi, 2pi].
        3. Choose a non-default color scheme.
        4. Include a color scale bar for each subplot.
    """
    #establish the function:
    x = np.linspace(-2*np.pi, 2*np.pi, 200)
    y = x.copy()
    X, Y = np.meshgrid(x, y)
    g = (np.sin(X) * np.sin(Y))/(x*y)

    #create figure
    fig, axes = plt.subplots(1,2)

    #create the heat map of g
    ax1 = plt.subplot(121)
    plt.pcolormesh(X, Y, g, cmap='magma', shading = 'auto')
    plt.title('Heat Map of g(x,y)')
    plt.xlim(-2*np.pi, 2*np.pi)
    plt.ylim(-2*np.pi, 2*np.pi)
    plt.colorbar()

    #create the coontour map of g:
    ax2 = plt.subplot(122)
    plt.contour(X, Y, g, 10, cmap='viridis')
    plt.title('Contour Map of g(x,y)')
    plt.xlim(-2*np.pi, 2*np.pi)
    plt.ylim(-2*np.pi, 2*np.pi)
    plt.colorbar()

    #Plot the figure
    plt.tight_layout()
    plt.show()