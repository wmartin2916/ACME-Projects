# solutions.py
"""Volume 1: The Page Rank Algorithm.
Will Martin
Section 2
March 17 2025
"""

import numpy as np
import networkx as nx
from scipy import linalg as la
from itertools import combinations
import re

# Problems 1-2
class DiGraph:
    """A class for representing directed graphs via their adjacency matrices.

    Attributes:
        (fill this out after completing DiGraph.__init__().)
    """
    # Problem 1
    def __init__(self, A, labels=None):
        """Modify A so that there are no sinks in the corresponding graph,
        then calculate Ahat. Save Ahat and the labels as attributes.

        Parameters:
            A ((n,n) ndarray): the adjacency matrix of a directed graph.
                A[i,j] is the weight of the edge from node j to node i.
            labels (list(str)): labels for the n nodes in the graph.
                If None, defaults to [0, 1, ..., n-1].
        """
        # make sure the labels and nodes have the same dimension
        if labels != None:
            if len(labels) != A.shape[0]:
                raise ValueError("Dimensions not equal")
        m, n = A.shape
        # go through the columns
        for i in range(n):
            # initialize count
            g = 0
            for entry in A[:,i]:
                if entry == 0:
                    g += 1
            if g == n:
                for x in range(m):
                    A[x, i] = 1
        # sum each column
        sums = np.sum(A, axis=0)
        # check if the labels are None and set default
        if labels is None:
            labels = [i for i in range(n)]
        # Normalize A
        A = A / sums
        # initialize A and labels
        self.labels = labels
        self.Ahat = A



    # Problem 2
    def linsolve(self, epsilon=0.85):
        """Compute the PageRank vector using the linear system method.

        Parameters:
            epsilon (float): the damping factor, between 0 and 1.

        Returns:
            dict(str -> float): A dictionary mapping labels to PageRank values.
        """
        # initialize variables
        m, n = self.Ahat.shape
        A = self.Ahat
        I = np.identity(n)
        one = np.ones(n)
        # solve the system using linalg
        solution = la.solve(I - epsilon*A, ((1-epsilon)/n) * one)
        # initialize a dictionary
        dic = dict()
        # iterate through the labels and update dictionary
        for i, label in enumerate(self.labels):
            dic[label] = solution[i]
        return dic



    # Problem 2
    def eigensolve(self, epsilon=0.85):
        """Compute the PageRank vector using the eigenvalue method.
        Normalize the resulting eigenvector so its entries sum to 1.

        Parameters:
            epsilon (float): the damping factor, between 0 and 1.

        Return:
            dict(str -> float): A dictionary mapping labels to PageRank values.
        """
        A = self.Ahat
        m, n = A.shape
        E = np.ones((n, n))
        # Define B using the lab file
        B = epsilon * A + ((1-epsilon)/n) * E
        # Find the largest normalized eigenvector
        eig = la.eig(B)[1][:,0] / np.sum(la.eig(B)[1][:,0])
        #initialize a dictionary
        dic = dict()
        # iterate through the labels and update dictionary
        for i, label in enumerate(self.labels):
            dic[label] = eig[i]
        return dic


    # Problem 2
    def itersolve(self, epsilon=0.85, maxiter=100, tol=1e-12):
        """Compute the PageRank vector using the iterative method.

        Parameters:
            epsilon (float): the damping factor, between 0 and 1.
            maxiter (int): the maximum number of iterations to compute.
            tol (float): the convergence tolerance.

        Return:
            dict(str -> float): A dictionary mapping labels to PageRank values.
        """
        # initialize variables
        A = self.Ahat
        m, n = A.shape
        one = np.ones(n)
        # Initial guess
        p0 = np.array([1/n for k in range(n)])
        # iterate through the max iterations
        for i in range(maxiter):
            # update our guess using the iterative technique
            p1 = epsilon*A@p0 + ((1-epsilon)/n)*one
            if la.norm(p1 - p0, ord=1) < tol:
                break
            p0 = p1
        #initialize a dictionary
        dic = dict()
        # iterate through the labels and update dictionary
        for i, label in enumerate(self.labels):
            dic[label] = p1[i]
        return dic


# Problem 3
def get_ranks(d):
    """Construct a sorted list of labels based on the PageRank vector.

    Parameters:
        d (dict(str -> float)): a dictionary mapping labels to PageRank values.

    Returns:
        (list) the keys of d, sorted by PageRank value from greatest to least.
    """
    # unzip the passed in dictionary and get the keys and values
    l = [(-val, key) for key, val in zip(d.keys(), d.values())]
    # sort the list 
    l.sort()
    # return keys from largest to smallest
    return[i[1] for i in l]

# Problem 4
def rank_websites(filename="web_stanford.txt", epsilon=0.85):
    """Read the specified file and construct a graph where node j points to
    node i if webpage j has a hyperlink to webpage i. Use the DiGraph class
    and its itersolve() method to compute the PageRank values of the webpages,
    then rank them with get_ranks(). If two webpages have the same rank,
    resolve ties by listing the webpage with the larger ID number first.

    Each line of the file has the format
        a/b/c/d/e/f...
    meaning the webpage with ID 'a' has hyperlinks to the webpages with IDs
    'b', 'c', 'd', and so on.

    Parameters:
        filename (str): the file to read from.
        epsilon (float): the damping factor, between 0 and 1.

    Returns:
        (list(str)): The ranked list of webpage IDs.
    """
    # create a regex pattern
    pattern = re.compile(r"([\d]+)[\/|\n]", re.MULTILINE)   
    # open the file and read it to data
    with open(filename, 'r') as myfile:
        data1 = myfile.read()                           
    # set sites using the pattern
    sites = pattern.findall(data1)
    # make it a set
    sites = set(sites)
    # initialize A dimensions
    A = np.zeros((len(sites), len(sites)))  
    # create a list of the sites and sort
    siteslist = list(sites)
    siteslist = list(np.sort(siteslist))            
    # read lines
    with open(filename, 'r') as myfile:
        data2 = myfile.readlines()
    # iterate through the lines and separate IDs to see if there is a link
    for line in data2:
        path = pattern.findall(line)
        index = siteslist.index(path[0])  
    # if there is a link, add it to the adjacency matrix
        for link in path[1:]:
            A[siteslist.index(link), index] += 1
    graph = DiGraph(A, siteslist)
    ranks = graph.itersolve(epsilon)
    return get_ranks(ranks)


# Problem 5
def rank_ncaa_teams(filename, epsilon=0.85):
    """Read the specified file and construct a graph where node j points to
    node i with weight w if team j was defeated by team i in w games. Use the
    DiGraph class and its itersolve() method to compute the PageRank values of
    the teams, then rank them with get_ranks().

    Each line of the file has the format
        A,B
    meaning team A defeated team B.

    Parameters:
        filename (str): the name of the data file to read.
        epsilon (float): the damping factor, between 0 and 1.

    Returns:
        (list(str)): The ranked list of team names.
    """
    # initialize a set and list
    teams = set()
    games = []
    # open the file and readlines
    with open(filename, 'r') as gamefile:
        gamefile.readline()        
        # iterate through lines and strip to add the teams
        for line in gamefile:
            game = line.strip().split(',')
            games.append(game)
            teams.add(game[1])
            teams.add(game[0])
    teams = list(teams)
    # set the dimension n
    n = len(teams)
    # initialize a dictionary of the teams
    team_dict = dict(zip(teams, np.arange(n)))     
    # initialize the adjacency matrix
    A = np.zeros((n,n))
    # iterate through games and add count to the winners
    for game in games:
        A[team_dict[game[0]], team_dict[game[1]]] = A[team_dict[game[0]], team_dict[game[1]]] + 1
    graph = DiGraph(A, teams)
    ranks = graph.itersolve(epsilon)
    return get_ranks(ranks)


# Problem 6
def rank_actors(filename="top250movies.txt", epsilon=0.85):
    """Read the specified file and construct a graph where node a points to
    node b with weight w if actor a and actor b were in w movies together but
    actor b was listed first. Use NetworkX to compute the PageRank values of
    the actors, then rank them with get_ranks().

    Each line of the file has the format
        title/actor1/actor2/actor3/...
    meaning actor2 and actor3 should each have an edge pointing to actor1,
    and actor3 should have an edge pointing to actor2.
    """
    # create the directed graph
    dg = nx.DiGraph() 
    # create a regex pattern
    pattern = re.compile(r"(.*)\n")   
    # open the file and read the lines to data
    with open(filename, 'r', encoding="utf-8") as movfile:       
        data = movfile.readlines()
    # iterate through the lines
    for line in data:              
        # split the lines and format the data to get the actors and pairs
        line = line.split('/')
        line[-1] = pattern.sub(r"\1", line[-1])
        actors = line[1:]
        pairs = combinations(actors, 2)
        # iterate through the pairs
        for ac1, ac2 in pairs:        
            # check if there is an edge     
            if dg.has_edge(ac2, ac1):
                # add to the edge
                dg[ac2][ac1]["weight"] += 1
            else:
                # create an edge
                dg.add_edge(ac2, ac1, weight = 1)
    return get_ranks(nx.pagerank(dg, alpha=epsilon))


if __name__ == "__main__":
    answer4 = rank_websites(filename="web_stanford.txt", epsilon=0.85)
    print(answer4[:3])
    answer5 = rank_ncaa_teams(filename="ncaa2010.csv", epsilon=0.85)
    print(answer5[:3])
    answer6 = rank_actors(filename="top250movies.txt", epsilon=0.7)
    print(answer6[:3])