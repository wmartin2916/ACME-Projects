# image_segmentation.py
"""Volume 1: Image Segmentation.
Will Martin
Section 2
11/13/2024
"""

import numpy as np
from scipy import sparse
from imageio.v3 import imread
from scipy import linalg as la
from scipy.sparse import linalg as spla
from matplotlib import pyplot as plt

# Problem 1
def laplacian(A):
    """Compute the Laplacian matrix of the graph G that has adjacency matrix A.

    Parameters:
        A ((N,N) ndarray): The adjacency matrix of an undirected graph G.

    Returns:
        L ((N,N) ndarray): The Laplacian matrix of G.
    """
    degree = np.diag(A.sum(axis=1)) #create the degree matrix
    lap = degree - A #compute the laplacian
    return lap


# Problem 2
def connectivity(A, tol=1e-8):
    """Compute the number of connected components in the graph G and its
    algebraic connectivity, given the adjacency matrix A of G.

    Parameters:
        A ((N,N) ndarray): The adjacency matrix of an undirected graph G.
        tol (float): Eigenvalues that are less than this tolerance are
            considered zero.

    Returns:
        (int): The number of connected components in G.
        (float): the algebraic connectivity of G.
    """
    lap = laplacian(A) #run the laplacian function on A
    lambdas = np.real(la.eig(lap)[0]) #compute the eigenvalues using scipy
    connected = 0 #initialize
    for l in lambdas:
        if l < tol: #count eigenvalues less than the tolerance
            connected +=1
    eigenvalues = np.delete(lambdas, np.argmax(lambdas))
    algebraic_connectivity = np.min(eigenvalues)
    return connected, algebraic_connectivity #return the total eigenvalues and algebraic connectivity


# Helper function for problem 4.
def get_neighbors(index, radius, height, width):
    """Calculate the flattened indices of the pixels that are within the given
    distance of a central pixel, and their distances from the central pixel.

    Parameters:
        index (int): The index of a central pixel in a flattened image array
            with original shape (radius, height).
        radius (float): Radius of the neighborhood around the central pixel.
        height (int): The height of the original image in pixels.
        width (int): The width of the original image in pixels.

    Returns:
        (1-D ndarray): the indices of the pixels that are within the specified
            radius of the central pixel, with respect to the flattened image.
        (1-D ndarray): the euclidean distances from the neighborhood pixels to
            the central pixel.
    """
    # Calculate the original 2-D coordinates of the central pixel.
    row, col = index // width, index % width

    # Get a grid of possible candidates that are close to the central pixel.
    r = int(radius)
    x = np.arange(max(col - r, 0), min(col + r + 1, width))
    y = np.arange(max(row - r, 0), min(row + r + 1, height))
    X, Y = np.meshgrid(x, y)

    # Determine which candidates are within the given radius of the pixel.
    R = np.sqrt(((X - col)**2 + (Y - row)**2))
    mask = R < radius
    return (X[mask] + Y[mask]*width).astype(int), R[mask]


# Problems 3-6
class ImageSegmenter:
    """Class for storing and segmenting images."""

    # Problem 3
    def __init__(self, filename):
        """Read the image file. Store its brightness values as a flat array."""
        image = imread(filename) / 255 #read in the image
        self.ogimage = image 
        if np.ndim(self.ogimage) == 3: #check if color
            self.brightness = image.mean(axis=2) #assign the brightness
        else:
            self.brightness = self.ogimage
        self.brightnessf = np.ravel(self.brightness) #flatten the matrix

    # Problem 3
    def show_original(self):
        """Display the original image."""
        plt.figure() #set the figure
        if len(self.ogimage.shape) == 2: #check to see if color or not
            plt.imshow(self.ogimage, cmap="gray")
        else:
            plt.imshow(self.ogimage)
        plt.axis("off")
        plt.show #plot the image

    # Problem 4
    def adjacency(self, r=5., sigma_B2=.02, sigma_X2=3.):
        """Compute the Adjacency and Degree matrices for the image graph."""
        A = sparse.lil_matrix((len(self.brightnessf), len(self.brightnessf))) #intialize A
        m,n = A.shape #set m and n to the shape of A
        D = np.empty(m) #initialize D
        #print(f"self.brightness.shape: {self.brightness.shape}")

        height, width = self.brightness.shape #find the height and width for get_neighbors
        brightness_dis = []
        for i in range(0, m): #iterate to m
            brightness_dis = []
            weights = []
            indices, distances = get_neighbors(i, r, height, width) #get the distances and indices using the earlier get_neighbors function
            for index in indices:
                brightness_dis.append(abs(self.brightnessf[i] - self.brightnessf[index])) #appends the distances to the list
            for j, b_dis in enumerate(brightness_dis):
                weights.append(np.e **(-b_dis/sigma_B2 - (distances[j] / sigma_X2))) #adds the weights to the list
            A[i, indices] = weights # put the weights in A
            D[i] = sum(weights) #let the ith entry of D be the sum of the weights
        return sparse.csc_matrix(A), D

    # Problem 5
    def cut(self, A, D):
        """Compute the boolean mask that segments the image."""

        L = sparse.csgraph.laplacian(A) #let L be the laplacian matrix of A
        exp = np.power(D, -.5) #find D^-1/2
        sparse_diag = sparse.diags(exp) #create the sparse diagonal matrix
        lab_matrix = sparse_diag @ (L @ sparse_diag) #multiply the matrices
        values, vectors = sparse.linalg.eigsh(lab_matrix, which='SM', k=2) #finds the smallest eigenvalues/vectors
        fiedler = vectors[:, 1] #store the vector corresponding to the second smallest eigenvalue
        mask = fiedler.reshape(self.brightness.shape) #reshape the vector to align wth the image
        boolean = mask > 0 #find the boolean mask
        return boolean

    # Problem 6
    def segment(self, r=5., sigma_B=.02, sigma_X=3.):
        """Display the original image and its segments."""
        A, D = self.adjacency(r, sigma_B, sigma_X) #Find the adjacency matrix A and the degree matrix D
        mask = self.cut(A,D) #find the mask to segment the image
        inverted_mask = ~mask #find the inverted mask
        if self.ogimage.ndim < 3: # check if the image is grayscale
            plt.subplot(131) 
            plt.imshow(self.ogimage, cmap='gray') #plot the original imagge
            plt.axis('off')
            plt.subplot(132)
            plt.imshow(self.ogimage*mask, cmap='gray') #plot with the mask
            plt.axis('off')
            plt.subplot(133)
            plt.imshow(self.ogimage * inverted_mask, cmap='gray') #plot with the inverted mask
            plt.axis('off')
        else:
            mask = np.dstack((mask, mask, mask)) #compute the mask for a color image
            inverted_mask = ~mask #find the inverted mask from the new computed mask
            plt.subplot(131)
            plt.imshow(self.ogimage) #plot the original color image
            plt.axis('off')
            plt.subplot(132)
            plt.imshow(self.ogimage*mask) #plot the image with the mask
            plt.axis('off')
            plt.subplot(133)
            plt.imshow(self.ogimage * inverted_mask) #plot the image with the inverted mask
            plt.axis('off')
        plt.show() #show the 3 subplots


if __name__ == '__main__':
    ImageSegmenter("dream_gray.png").segment()
    ImageSegmenter("dream.png").segment()
