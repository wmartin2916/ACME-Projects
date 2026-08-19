"""Volume 1: The SVD and Image Compression."""

"Will Martin"
"Section 2"
"11/20/2024"

import numpy as np
from imageio.v3 import imread
from scipy import linalg as la
from matplotlib import pyplot as plt


# Problem 1
def compact_svd(A, tol=1e-6):
    """Compute the truncated SVD of A.

    Parameters:
        A ((m,n) ndarray): The matrix (of rank r) to factor.
        tol (float): The tolerance for excluding singular values.

    Returns:
        ((m,r) ndarray): The orthonormal matrix U in the SVD.
        ((r,) ndarray): The singular values of A as a 1-D array.
        ((r,n) ndarray): The orthonormal matrix V^H in the SVD.
    """
    AH_A = A.conj().T @ A #define A^H A
    lam, V = np.linalg.eigh(AH_A) #assign lambdas and  V
    sing = np.sqrt(np.maximum(lam, 0)) #calculate singular values
    sort = np.argsort(sing)[::-1] #sort the singular values
    sing = sing[sort] 
    V = V[:, sort] #Sort the eigenvectors
    r = np.sum(sing > tol) #count the nonzero singular values
    sigma1 = sing[:r] #Take only the positive
    V1 = V[:, :r] #Keep only corresponding eigenvectors
    U1 = (A@V1) / sigma1 #Construct the array
    return U1, sigma1, V1.conj().T 


# Problem 2
def visualize_svd(A):
    """Plot the effect of the SVD of A as a sequence of linear transformations
    on the unit circle and the two standard basis vectors.
    """
    theta = np.linspace(0, 2*np.pi, 200) #generate the unit circle points
    X = np.array([np.cos(theta), np.sin(theta)])
    B = np.array([[1,0],[0,1]]) #standard basis vectors
    U, sigma, Vh = la.svd(A, full_matrices=True) #calculate the svd
    Vh_X = Vh @ X #right singular vectors applied to the unit circle
    sigma_vh_x = np.diag(sigma) @ Vh_X #Scale the transformed points
    u_sigma_vh_x = U@sigma_vh_x #apply the left singular vector
    plt.figure(figsize=(10,10))

    #Plot the Unit circles!:
    plt.subplot(2,2,1)
    plt.plot(X[0], X[1], label="Unit Circle")
    plt.quiver([0,0],[0,0],B[0,:],B[1,:], angles='xy', scale_units = 'xy', scale=1)
    plt.axis("equal")
    plt.title("Original Unit Circle and Basis Vectors")

    plt.subplot(2,2,2)
    plt.plot(Vh_X[0], Vh_X[1], label="Vh @ Unit Circle")
    plt.quiver([0,0],[0,0], Vh[:, 0], Vh[:, 1], angles='xy', scale_units='xy', scale=1, color='red', label='Transformed Basis')
    plt.axis("equal")
    plt.title("After Applying Vh")

    plt.subplot(2,2,3)
    plt.plot(sigma_vh_x[0], sigma_vh_x[1], label="Sigma @ (Vh@Unit Circle)")
    plt.quiver([0,0],[0,0],np.diag(sigma) @ Vh[:,0], np.diag(sigma) @ Vh[:,1], angles='xy', scale_units='xy', scale=1)
    plt.axis("equal")
    plt.title("After Applying Sigma")

    plt.subplot(2,2,4)
    plt.plot(u_sigma_vh_x[0], u_sigma_vh_x[1], label="U @(sigma@(Vh@Unitcircle))")
    plt.quiver([0,0],[0,0], U[:,0], U[:, 1], angles='xy', scale_units = 'xy', scale=1)
    plt.axis("equal")
    plt.title("After Applying U")
    
    plt.show()



# Problem 3
def svd_approx(A, s):
    """Return the best rank s approximation to A with respect to the 2-norm
    and the Frobenius norm, along with the number of bytes needed to store
    the approximation via the truncated SVD.

    Parameters:
        A ((m,n), ndarray)
        s (int): The rank of the desired approximation.

    Returns:
        ((m,n), ndarray) The best rank s approximation of A.
        (int) The number of entries needed to store the truncated SVD.
    """
    U, sigma, Vh = la.svd(A, full_matrices=False) #calculate compact svd
    rank = np.linalg.matrix_rank(A) #calculate rank
    if s > rank: #check if valid rank input
        raise ValueError("k is greater than the rank")
    U_s = U[:, :s] #Find U, sigma, and Vh for the first s components
    sigma_s = sigma[:s] 
    Vh_s = Vh[:s, :]
    A_s = U_s @ np.diag(sigma_s) @ Vh_s #find the approximation of rank-s
    storage = U_s.size + sigma_s.size + Vh_s.size #compute the storage size
    return A_s, storage
    


# Problem 4
def lowest_rank_approx(A, err):
    """Return the lowest rank approximation of A with error less than 'err'
    with respect to the matrix 2-norm, along with the number of bytes needed
    to store the approximation via the truncated SVD.

    Parameters:
        A ((m, n) ndarray)
        err (float): Desired maximum error.

    Returns:
        A_s ((m,n) ndarray) The lowest rank approximation of A satisfying
            ||A - A_s||_2 < err.
        (int) The number of entries needed to store the truncated SVD.
    """
    U, sigma, Vh = la.svd(A, full_matrices=False) #calculate compact svd

    if err <= sigma[-1]: #make sure the error is valid
        raise ValueError("Err is less than or equal to smallest singular value")
    
    k = np.argmax(sigma<err) #calculate the rank where largest singular value < error)
    U_k = U[:, :k] #find U, sigma, and Vh for the first k components
    sigma_k = sigma[:k]
    Vh_k = Vh[:k, :]
    Ak = U_k @ np.diag(sigma_k) @Vh_k #find the rank approximation
    storage = U_k.size +sigma_k.size + Vh_k.size #calculate storage size
    return Ak, storage


# Problem 5
def compress_image(filename, s):
    """Plot the original image found at 'filename' and the rank s approximation
    of the image found at 'filename.' State in the figure title the difference
    in the number of entries used to store the original image and the
    approximation.

    Parameters:
        filename (str): Image file path.
        s (int): Rank of new image.
    """
    image = imread(filename) #read in the passed in image
    is_grayscale = len(image.shape) == 2 #check if the image is in grayscale or not
    if is_grayscale: #if the image is grayscale:
        compressed_img, storage_compressed = svd_approx(image, s) #run the svd approx function on the image and given rank
        storage_og = image.size #set the storage of the original to the size of the orginal
        compressed_img = np.clip(compressed_img, 0, 255) #Clip the values to a valid range
        plt.figure(figsize=(10,5)) #initialize the plot
        plt.subplot(1,2,1) #for the first subplot
        plt.imshow(image, cmap="gray") #plot the orignal image
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(1,2,2) #for the second subplot
        plt.imshow(compressed_img, cmap="gray")#plot the compressed image
        plt.title(f"Rank-{s} Approximation") #title it by rank
        plt.axis("off")

    else: #if the image is in color:
        R, G, B = image[:,:,0], image[:,:,1], image[:,:,2] #assign the RGB from the original image
        R_compressed, R_storage = svd_approx(R, s) #apply the svd approximation to R
        G_compressed, G_storage = svd_approx(G, s) #apply the svd approximation to G
        B_compressed, B_storage = svd_approx(B, s) #apply the svd approximation to B
        compressed_img = np.dstack((R_compressed, G_compressed, B_compressed)) #re-stack the RGB to form the image
        compressed_img = np.clip(compressed_img, 0, 255).astype(image.dtype) #clip the values ot a valid range
        storage_compressed = R_storage + G_storage + B_storage #calculate the storage of the compressed image
        storage_og = image.size #calculate the storage from the original image

        plt.figure(figsize=(10,5)) #initialize the plot
        plt.subplot(1,2,1) #for the first subplot:
        plt.imshow(image) #print the original image
        plt.title("Original Image") 
        plt.axis("off")

        plt.subplot(1,2,2) #for the second subplot:
        plt.imshow(compressed_img) #print the compressed image
        plt.title(f"Rank-{s} Approximation") #title it based on the rank
        plt.axis("off")
    
    #Plot both figures
    plt.suptitle(f"Storage Difference: Original = {storage_og}, Compressed = {storage_compressed}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    A = np.array([[3,1],[1,2]])
    visualize_svd(A)
    compress_image("hubble.jpg", 20)