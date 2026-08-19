# breadth_first_search.py
"""Volume 2: Breadth-First Search.
Will Martin
Section 2
10/27/2024
"""

import networkx as nx
from numpy import mean
from collections import deque
from matplotlib import pyplot as plt

# Problems 1-3
class Graph:
    """A graph object, stored as an adjacency dictionary. Each node in the
    graph is a key in the dictionary. The value of each key is a set of
    the corresponding node's neighbors.

    Attributes:
        d (dict): the adjacency dictionary of the graph.
    """
    def __init__(self, adjacency={}):
        """Store the adjacency dictionary as a class attribute"""
        self.d = dict(adjacency)

    def __str__(self):
        """String representation: a view of the adjacency dictionary."""
        return str(self.d)

    # Problem 1
    def add_node(self, n):
        """Add n to the graph (with no initial edges) if it is not already
        present.

        Parameters:
            n: the label for the new node.
        """
        if n not in self.d:
            self.d[n] = set() #set the node


    # Problem 1
    def add_edge(self, u, v):
        """Add an edge between node u and node v. Also add u and v to the graph
        if they are not already present.

        Parameters:
            u: a node label.
            v: a node label.
        """
        if u not in self.d: #add nodes if they arent already there
            self.add_node(u)
        if v not in self.d:
            self.add_node(v)

        self.d[u].add(v)#add edge in one direction
        self.d[v].add(u)#add edge in other direction

    # Problem 1
    def remove_node(self, n):
        """Remove n from the graph, including all edges adjacent to it.

        Parameters:
            n: the label for the node to remove.

        Raises:
            KeyError: if n is not in the graph.
        """
        if n not in self.d: #make sure the node exists
            raise KeyError(f"Node {n} is not in the graph")
        
        for neighbor in self.d[n]: #remove node from adjacency lists
            self.d[neighbor].remove(n)

        del self.d[n] #delete node

    # Problem 1
    def remove_edge(self, u, v):
        """Remove the edge between nodes u and v.

        Parameters:
            u: a node label.
            v: a node label.

        Raises:
            KeyError: if u or v are not in the graph, or if there is no
                edge between u and v.
        """
        #make sure the edges exist
        if u not in self.d or v not in self.d:
            raise KeyError("Node not found")
        if v not in self.d[u] or u not in self.d[v]:
            raise KeyError("Edge not found")
        #delete the edges
        self.d[u].remove(v)
        self.d[v].remove(u)

    # Problem 2
    def traverse(self, source):
        """Traverse the graph with a breadth-first search until all nodes
        have been visited. Return the list of nodes in the order that they
        were visited.

        Parameters:
            source: the node to start the search at.

        Returns:
            (list): the nodes in order of visitation.

        Raises:
            KeyError: if the source node is not in the graph.
        """
        if source not in self.d:
            raise KeyError("Source not found")
        visited = set() #Track nodes
        queue = deque([source]) #create the queue
        order = [] #list to show the order
        while queue:
            node = queue.popleft() #take the node from the front of the queue
            if node not in visited:
                visited.add(node)
                order.append(node)
                #add unvisited neighbors
                for neighbor in self.d[node]:
                    if neighbor not in visited:
                        queue.append(neighbor)
        return order

    # Problem 3
    def shortest_path(self, source, target):
        """Begin a BFS at the source node and proceed until the target is
        found. Return a list containing the nodes in the shortest path from
        the source to the target, including endoints.

        Parameters:
            source: the node to start the search at.
            target: the node to search for.

        Returns:
            A list of nodes along the shortest path from source to target,
                including the endpoints.

        Raises:
            KeyError: if the source or target nodes are not in the graph.
        """
        if source not in self.d or target not in self.d:
            raise KeyError("Node not found")
        if source == target:
            return [source]
        queue = deque([[source]]) #initialize a queue of paths
        visited = set([source]) #keep track of visited nodes

        while queue:
            path = queue.popleft() #find the current path
            node = path[-1] #The last node
        #Check the neighbors
            for neighbor in self.d[node]:
                if neighbor == target:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])
        return [] #if no path is found


# Problems 4-6
class MovieGraph:
    """Class for solving the Kevin Bacon problem with movie data from IMDb."""

    # Problem 4
    def __init__(self, filename="movie_data.txt"):
        """Initialize a set for movie titles, a set for actor names, and an
        empty NetworkX Graph, and store them as attributes. Read the speficied
        file line by line, adding the title to the set of movies and the cast
        members to the set of actors. Add an edge to the graph between the
        movie and each cast member.

        Each line of the file represents one movie: the title is listed first,
        then the cast members, with entries separated by a '/' character.
        For example, the line for 'The Dark Knight (2008)' starts with

        The Dark Knight (2008)/Christian Bale/Heath Ledger/Aaron Eckhart/...

        Any '/' characters in movie titles have been replaced with the
        vertical pipe character | (for example, Frost|Nixon (2008)).
        """
        #initialize the sets and grpah
        self.movies = set()
        self.actors = set()
        self.graph = nx.Graph()
        #Open and read file
        with open(filename, "r") as file:
            for line in file:
                parts = line.strip().split('|') #Split by |
                if len(parts) < 2:
                    continue #skip lines with no actors
                movie_title = parts[0]
                cast_members = parts[1:]
                #add movie title
                self.movies.add(movie_title)
                self.actors.update(cast_members)
                #Add the movie as a node
                self.graph.add_node(movie_title, type="movie")
                #Add edges between movie and cast member
                for actor in cast_members:
                    self.graph.add_node(actor, type="actor")
                    self.graph.add_edge(movie_title, actor)
                

    # Problem 5
    def path_to_actor(self, source, target):
        """Compute the shortest path from source to target and the degrees of
        separation between source and target.

        Returns:
            (list): a shortest path from source to target, including endpoints and movies.
            (int): the number of steps from source to target, excluding movies.
        """
        if source not in self.actors or target not in self.actors:
            raise KeyError("Actor not in the graph")
        
        try:
            path = nx.shortest_path(self.graph, source=source, target=target)
            degrees_of_separation = sum(
                1 for i in range(len(path) - 1)
                if self.graph.node[path[i]]['type'] == 'actor' and self.graph.nodes[path[i + 1]]['type'] == 'actor'
            )

            return path, degrees_of_separation
        
        except nx.NetworkXNoPath:
            raise nx.NetworkXNoPath(f"No path found")



    # Problem 6
    def average_number(self, target):
        """Calculate the shortest path lengths of every actor to the target
        (not including movies). Plot the distribution of path lengths and
        return the average path length.

        Returns:
            (float): the average path length from actor to target.
        """
        if target not in self.actors:
            raise KeyError("actor not in graph")
        
        # Compute shortest path lengths to the target actor from all reachable nodes
        path_lengths = nx.single_source_shortest_path_length(self.graph, target)
        
        # Filter to include only actor-actor paths (exclude movies)
        actor_path_lengths = {
            source: length // 2  # Each actor-actor link is two steps (actor-movie-actor)
            for source, length in path_lengths.items()
            if self.graph.nodes[source].get("type") == "actor"
        }
        
        # Calculate the average path length
        avg_path_length = sum(actor_path_lengths.values()) / len(actor_path_lengths)
        
        # Plot the histogram of path lengths
        plt.hist(
            actor_path_lengths.values(), bins=[i - 0.5 for i in range(max(actor_path_lengths.values()) + 2)]
        )
        plt.xlabel("Degrees of Separation")
        plt.ylabel("Frequency")
        plt.title(f"Distribution of Path Lengths to {target}")
        plt.show()
        
        return avg_path_length
