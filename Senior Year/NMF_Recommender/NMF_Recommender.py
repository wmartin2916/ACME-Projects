import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error

class NMFRecommender:

    def __init__(self, random_state=15, rank=2, maxiter=200, tol=1e-3):
        """
        Save the parameter values as attributes.
        """
        self.random_state = random_state
        self.rank = rank
        self.maxiter = maxiter
        self.tol = tol
  

    def _initialize_matrices(self, m, n):
        """
        Initialize the W and H matrices.
        
        Parameters:
            m (int): the number of rows
            n (int): the number of columns
        Returns:
            W ((m,k) array)
            H ((k,n) array)
        """
        # Set the random seed
        np.random.seed(self.random_state)

        # Initialize W and H with random values in [0,1).
        W = np.random.random((m, self.rank))
        H = np.random.random((self.rank, n))

        return W, H


    def _compute_loss(self, V, W, H):
        """
        Compute the loss of the algorithm according to the 
        Frobenius norm.
        
        Parameters:
            V ((m,n) array): the array to decompose
            W ((m,k) array)
            H ((k,n) array)
        Returns:
            Frobenius norm of V - WH (float)
        """
        return np.linalg.norm(V - W @ H, ord='fro')


    def _update_matrices(self, V, W, H):
        """
        The multiplicative update step to update W and H
        Return the new W and H (in that order).
        
        Parameters:
            V ((m,n) array): the array to decompose
            W ((m,k) array)
            H ((k,n) array)
        Returns:
            New W ((m,k) array)
            New H ((k,n) array)
        """
        # Perform multiplicative update step
        eps = 1e-10
        # Update H and W 
        H_new = H * ((W.T @ V) / ((W.T @ W @ H) + eps))
        W_new = W * ((V @ H_new.T) / ((W @ H_new @ H_new.T) + eps))
        return W_new, H_new



    def fit(self, V):
        """
        Fits W and H weight matrices according to the multiplicative 
        update algorithm. Save W and H as attributes and return them.
        
        Parameters:
            V ((m,n) array): the array to decompose
        Returns:
            W ((m,k) array)
            H ((k,n) array)
        """
        m, n = V.shape
        W, H = self._initialize_matrices(m, n)
        # Update until tolerance is met
        for _ in range(self.maxiter):
            W, H = self._update_matrices(V, W, H)
            # Compute loss
            loss = self._compute_loss(V, W, H)
            if loss < self.tol:
                break
        self.W = W
        self.H = H
        return W, H


    def reconstruct(self):
        """
        Reconstruct and return the decomposed V matrix for comparison against 
        the original V matrix. Use the W and H saved as attrubutes.
        
        Returns:
            V ((m,n) array): the reconstruced version of the original data
        """
        return self.W @ self.H


def prob4(rank=2):
    """
    Run NMF recommender on the grocery store example.
    
    Returns:
        W ((m,k) array)
        H ((k,n) array)
        The number of people with higher component 2 than component 1 scores (float)
    """
    V = np.array([[0, 1, 0, 1, 2, 2],
                  [2, 3, 1, 1, 2, 2],
                  [1, 1, 1, 0, 1, 1],
                  [0, 2, 3, 4, 1, 1],
                  [0, 0, 0, 0, 1, 0]])
    # Call nmf class
    nmf = NMFRecommender(rank=rank)
    W, H = nmf.fit(V)
    # Count amount with larger component 2
    num = float(np.sum(W[:, 1] > W[:, 0]))
    return W, H, num


def prob5(filename='artist_user.csv'):
    """
    Read in the file `artist_user.csv` as a Pandas dataframe. Find the optimal
    value to use as the rank as described in the lab pdf. Return the rank and the reconstructed matrix V.
    
    Returns:
        rank (int): the optimal rank
        V ((m,n) array): the reconstructed version of the data
    """
    # Read in artist_user data
    df = pd.read_csv(filename, index_col=0)
    X = df.values
    # Compute benchmark value
    benchmark = np.linalg.norm(X, ord='fro') * .0001
    # Search through ranks 10-15:
    for rank in range(10, 16):
        # fit the NMF model
        model = NMF(n_components=rank, init='random', random_state=0, max_iter=500)
        W = model.fit_transform(X)
        H = model.components_
        # Reconstruct matrix
        V_recon = W @ H
        # Find rmse and compare to benchmark
        rmse = np.sqrt(mean_squared_error(X, V_recon))
        if rmse < benchmark:
            return rank, V_recon
    # Return if nothing satisfies benchmark
    return rank, V_recon

def discover_weekly(userid, V):
    """
    Create the recommended weekly 30 list for a given user.
    
    Parameters:
        userid (int): which user to do the process for
        V ((m,n) array): the reconstructed array
        
    Returns:
        recom (list[str]): a list of strings that contains the names of the recommended artists
    """
    # Read in data
    artist_user = pd.read_csv('artist_user.csv', index_col=0)
    artists = pd.read_csv('artists.csv', index_col=0)
    # Match indices for consitency in data
    artist_user.index = pd.to_numeric(artist_user.index)
    artist_user.columns = pd.to_numeric(artist_user.columns)
    artists.index = pd.to_numeric(artists.index)

    # Find position of user ID
    user_position = artist_user.index.get_loc(userid)
    # Get listening history
    user_history = artist_user.loc[userid].values
    already_listened = user_history > 0
    # Get reconstructed scores
    scores = V[user_position].copy()
    # Remove artists they have already lsitened to by assigning low scores
    scores[already_listened] = -np.inf
    # Get indices of top 30 recommendations
    top30 = np.argsort(scores)[::-1][:30]
    artists_ids = artist_user.columns
    # Build the final reccomendation list:
    recom = [artists.loc[artists_ids[i]].iloc[0] for i in top30]
    return recom
    
    
