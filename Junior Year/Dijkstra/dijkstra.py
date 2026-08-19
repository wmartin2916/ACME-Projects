# dijkstra.py
"""Volume 2: Dijkstra's Algorithm
Will Martin
Section 2
11/14/2024
"""

# imports
from math import sqrt
from queue import PriorityQueue
from collections import defaultdict
import numpy as np

class Edge:
    """An edge object, which wraps the node and weight attributes into one
    object, allowing for insertion/deletion from a set using just
    the node attribute

    Attributes:
        node (str): the value for the node the edge is pointing to
        weight (int): the weight of the edge
    """
    def __init__(self, node, weight):
        self.node = node
        self.weight = weight

    def __hash__(self):
        """Use only node attribute for hashing"""
        return hash(self.node)

    def __eq__(self, other):
        """Use only node attribute for equality"""
        if isinstance(other, Edge):
            return self.node == other.node
        return self.node == other

    def __str__(self):
        """String representation: a tuple-like view of the node and weight"""
        return f"({str(self.node)}, {str(self.weight)})"

    def __repr__(self):
        """Repr is used when edges are displayed in a set"""
        return f"Edge({repr(self.node)}, {repr(self.weight)})"

# Problems 1-3
class Graph:
    """A graph object, stored as an adjacency dictionary. Each node in the
    graph is a key in the dictionary. The value of each key is a set of
    the corresponding node's neighbors (stored as tuples).

    Attributes:
        d (dict): the adjacency dictionary of the graph.
        directed (bool): true if the graph is a directed graph.
    """
    # Problem 1
    def __init__(self, adjacency={}, directed=False):
        """Store the adjacency dictionary and directed as class attributes"""
        self.d = adjacency if adjacency is not None else {} #initialize d
        self.directed = directed #initialize directed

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
        if not n in self.d:
            self.d[n] = set()

    # Problem 1
    def add_edge(self, u, v, weight=1.0):
        """Add a weighted edge between node u and node v.
        If an edge already exists between u and v, simply update the weight.
        Also add u and v to the graph if they are not already present.

        Parameters:
            u: a node label.
            v: a node label.
        """
        self.add_node(u) #add nodes u and v
        self.add_node(v)
        edge = Edge(v, weight)
        if edge in self.d[u]:
            self.d[u].remove(edge) #take it out if already present
        self.d[u].add(Edge(v, weight)) #add the edge to the other node
        if not self.directed: #check if a directed graph
            back = Edge(u, weight)
            if back in self.d[v]: #check if it already exists
                self.d[v].remove(back) #remove if it does
            self.d[v].add(back)

    # Problem 1
    def remove_node(self, n):
        """Remove n from the graph, including all edges adjacent to it.

        Parameters:
            n: the label for the node to remove.

        Raises:
            KeyError: if n is not in the graph.
        """
        if n not in self.d: #make sure the node exists
            raise KeyError("Node not in graph")
        for edges in self.d.values(): #remove edges pointing to the node
            edges.discard(Edge(n, 0))
        del self.d[n] #delete the node

    # Problem 1
    def remove_edge(self, u, v):
        """Remove the edge starting at u and ending at v.

        Parameters:
            u: a node label.
            v: a node label.

        Raises:
            KeyError: if u or v are not in the graph, or if there is no
                edge from u to v.
        """
        if u not in self.d or v not in self.d: #check if nodes exist
            raise KeyError("One or both of the nodes are not in the graph")
        edge = Edge(v, 0) 
        if edge not in self.d[u]: #check if the edge exists
            raise KeyError("This edge doesn't exist")
        self.d[u].remove(edge) #remove the edge
        if not self.directed: #check if graph is undirected
            back = Edge(u, 0)
            self.d[v].discard(back) #remove the edge

    # Problem 2
    def shortest_path(self, source, target):
        """Begin Dijkstra's at the source node and proceed until the target is
        found. Return an integer denoting the sum of weights along the shortest
        path from source to target along with a list of the path itself,
        including endpoints.

        Parameters:
            source: the node to start the search at.
            target: the node to search for.

        Returns:
            An int denoting the sum of weights along the shortest path
                from source to target
            A list of nodes along the shortest path from source to target,
                including the endpoints. The path should contain strings
                representing the nodes, not edge objects

        Raises:
            KeyError: if the source or target nodes are not in the graph.
        """
        if source not in self.d or target not in self.d: #check if in the graph
            raise KeyError("Source or Target node not in the graph")
        queue = PriorityQueue() #initialize the priority queue
        queue.put((0, source, [source]))
        visited = set()
        while not queue.empty(): #find the node with the smallest distance then pop it
            current_d, current_node, path = queue.get()
            if current_node in visited: #skip if the node was already visited
                continue
            visited.add(current_node) #mark the node by adding it to the visited set
            if current_node == target: #check if we hit the target
                return current_d, path #return the distance and path
            
            for edge in self.d[current_node]: #explore the neighbors
                if edge.node not in visited:
                    new_distance = current_d + edge.weight
                    new_path = path + [edge.node]
                    queue.put((new_distance, edge.node, new_path))
        return float("inf"), [] #return these if no path is found


# Constants
FILE_PATH = r"bathymetry.tt3"
START_LONG_LAT = (131.75, -5.52)
END_LONG_LAT = (128.657, -3.576)
METERS_PER_DEG = 111111 # Approximation for meters per degree of lat/long
FAULT_PLANE_RADIUS = 103587.2508/2 # Approximate radius for the fault plane, in meters
FAULT_RADIUS_DEG = FAULT_PLANE_RADIUS / METERS_PER_DEG  # radius of the fault plane approximated to degrees

class TsunamiModel(Graph):
    """A class representing a model for calculating time-based tsunami paths
    between two locations given the bathymetric (sea-depth) data of the area.

    Attributes:
        fault_plane_radius (float): Describes the radius (in arc-degrees)
        of the fault plane over which the tsunami forms, which is used to
        determine the proper starting point in time prediction.
        ncols, nrows (int): The number of columns and rows, respectively,
        in the bathymetry grid,
        lat_llcorner, long_llcorner (float) The longitude and latitude coordinates,
        respectively, of the lower-left corner of the bathymetry data grid.
        cellsize (float): The distance (in arc-degrees) between any two grid
        points in the bathymetric data.
        depths_grid (list[list[float]]): The grid of bathymetric data, each value
        represents the sea-depth at that location.
        long_lat_grid (list[list[float]]): The grid of latitude/longitude
        cooridnates corresponding to the locations of each bathymetric
        measurement in grid.
        start_point (tuple): Indeces corresponding to the starting point in grid
        of the tsunami.
        end_point (tuple): Indeces corresponding to the destination point in grid
        of the tsunami.

    Methods:
        calculate_tsunami_path(): Returns the estimated time (in minutes)
        and path for a tsunami to travel between start_point
        and end_point.
    """

    # Problems 3-4
    def __init__(self, filename, start_long_lat, end_long_lat,
                 fault_plane_radius=FAULT_RADIUS_DEG):
        """
        Initializes the TimeModel.

        Parameters:
        - start_long_lat (tuple): Tuple containing start longitude and latitude
        which represents the tsunami's origin point.
        - end_long_lat (tuple): Tuple containing end longitude and latitude
        which represents the location in the tsunami's path.
        - fault_plane_radius (float): Describes the radius (in arc-degrees)
        of the fault plane over which the tsunami forms, which is used to
        determine the proper starting point in time prediction.
        """
        # Call Graph constructor
        super().__init__(directed=True)

        # Read in bathymetry data from file
        self.ncols = 0
        self.nrows = 0
        self.long_llcorner = 0.0
        self.lat_llcorner = 0.0
        self.cellsize = 0.0
        self.depths_grid = []
        self.long_lat_grid = []
        self._read_file(filename)
        # Process longitude and latitude data
        self.fault_plane_radius = fault_plane_radius
        self._generate_long_lat_grid()
        

        

    # Problem 3
    def _read_file(self, filename):
        """
        Reads in the contents of the bathymetry datafile with filename
        and creates instance attributes with the relevant data.
        """
        with open(filename, 'r') as file: #read in the file
            #assign the variables by splitting data
            self.ncols = int(file.readline().split()[1])
            self.nrows = int(file.readline().split()[1])
            self.long_llcorner = float(file.readline().split()[1])
            self.lat_llcorner = float(file.readline().split()[1])
            self.cellsize = float(file.readline().split()[1])
            depths = [] #initialize depth list
            for _ in range(self.nrows): #iterate through rows and append depths
                row = list(map(float, file.readline().split()))
                depths.append(row)
            self.depths_grid = depths

    # Problem 3
    def _generate_long_lat_grid(self):
        """
        Generates a grid of longitude and latitude coordinates.

        Returns:
        - (list[list[float]]): Grid of longitude and latitude coordinates.
        """
        long_lat_grid = [] #intialize the grid
        for i in range(self.nrows): #iterate through the rows
            row = []
            for j in range(self.ncols): #iterate through the columns
                longitude = self.long_llcorner + j * self.cellsize #set long
                latitude = self.lat_llcorner + i * self.cellsize #set lat
                row.append((longitude, latitude)) #append to the row list
            long_lat_grid.append(row) #append to the long_lat_grid list
        self.long_lat_grid = long_lat_grid

    # Problem 4
    def _shifted_start(self, start_point, end_point):
        """
        Computes the shifted start value to line up with the edge of the fault
        plane in the direction of end_point.
        """
        dx = end_point[0] - start_point[0] #calculate distance between the vectors
        dy = end_point[1] - start_point[1]
        distance = np.sqrt(dx**2 + dy**2)
        #normalize and scale the vector
        shift_ratio = self.fault_plane_radius / distance
        shifted_long = start_point[0] + dx*shift_ratio
        shifted_lat = start_point[1] + dy*shift_ratio
        return (shifted_long, shifted_lat)
    # Problem 4
    def _long_and_lat(self, start_long_lat, end_long_lat):
        """
        Generates the instance attributes associated with latitude and
        longitude coordinates. Specifically, the starting and ending
        grid indices and the grid of longitude and latitude coordinates
        """
        self._generate_long_lat_grid() #generate the grid
        #Assign the start and end point
        self.start_point = self._get_nearest_point(self.long_lat_grid, start_long_lat)
        self.end_point = self._get_nearest_point(self.long_lat_grid, end_long_lat)


    def _get_nearest_point(self, long_lat_point):
        """
        Finds the closest grid point to a given longitude and latitude point.

        Parameters:
        - long_lat_point (tuple): Latitude and longitude coordinates.

        Returns:
        - (tuple): Indices of the closest grid point.
        """
        closest_value_diff = float("inf")  # Initialize a variable to track the closest value difference
        closest_position = (0, 0) # Initialize a variable to store the closest position

        # Iterate through the grid to find the closest grid point
        for i in range(len(self.long_lat_grid)):
            for j in range(len(self.long_lat_grid[i])):
                current_tuple = self.long_lat_grid[i][j]  # Get current grid point coordinates

                # Calculate the absolute difference between the points
                value_diff = sum(abs(x - y) for x, y in zip(long_lat_point, current_tuple))

                # Check if the current grid point is closer than the previously closest one
                # and self.depths_grid[closest_position[0]][closest_position[1]] < 0
                thing = self.depths_grid[i][j]
                if value_diff < closest_value_diff and thing < 0:
                    closest_value_diff = value_diff  # Update the closest value difference
                    closest_position = (i, j)  # Update the closest position
        return closest_position   # Return the indices of the closest grid point

    # Problem 5
    def _get_neighbors(self, node):
        """
        Retrieves neighboring nodes of a given node within the grid boundaries.
        A neighboring node is valid if it is in bounds and has a
        negative elevation.

        Parameters:
        - node (tuple): Coordinates of the current node (row, col).

        Returns:
        - (list): List of neighboring nodes.
        """
        row, col = node #initalize row, column, neighbor list
        neighbors = []
        #list possible moves
        possible_moves = [(-1,0), (1,0), (0,-1), (0,1)]
        #check each move
        for dr, dc in possible_moves:
            new_row, new_col = row +dr, col+dc
            if 0 <= new_row < self.nrows and 0 <= new_col < self.ncols:
                neighbors.append((new_row, new_col))
        return neighbors


    # Problem 5
    def _convert_path_to_long_lat(self, path):
        """
        Converts a path of grid points to a list of longitude and latitude coordinates.

        Parameters:
        - path (list): List of grid points.

        Returns:
        - (list): List of longitude and latitude coordinates.
        """
        long_lat_path = [] #initialize the list
        for row, col in path: #iterate through rows and columns
            long_lat = self.long_lat_grid[row][col] #find the path
            long_lat_path.append(long_lat) #append to the list
        return long_lat_path

    # Problem 5
    def get_time(self, d1, d2):
        """
        Estimates the time (in seconds) for a tsunami to travel between two
        adjacent grid points with depths d1 and d2 respectively.
        """
        d = (d1+d2)/2 #average depth
        wave_speed = np.sqrt(9.8*d) #wave speed is gravity*depth
        distance = self.cellsize * (111111) #distance using the given constant
        travel_time = distance/wave_speed if wave_speed > 0 else float('inf')
        return travel_time

    # Problem 6
    def _generate_graph(self):
        """
        Generates the graph used for Tsunami time prediction.
        Specifically, uses method of the Graph class to add edges
        between grid points below sea level, weighted by the get_time() method.
        Nodes are labeled by their zero-indexed location in grid.
        """
        #iterate through the rows and columns
        for row in range(self.nrows):
            for col in range(self.ncols):
        #check if current point is below sea level
                if self.depth_grid[row][col] < 0:
                    self.add_node((row,col))
                    neighbors = self._get_neighbors((row,col)) #get neighbors
                    for neighbor in neighbors: #iterate through the neighbors
                        n_row, n_col = neighbor
                        if self.depths_grid[n_row][n_col] < 0: #only add if neighbor is below sea level
                            travel_time = self._get_time(
                                self.depths_grid[row][col],
                                self.depths_grid[n_row][n_col]
                            )
                            self.add_edge((row,col), neighbor, travel_time)


    # Problem 6
    def calculate_tsunami_path(self):
        """
        Implementation of Dijkstra's algorithm on a grid to find the shortest
        time for a tsunami to get from self.start_point to self.end_point

        Returns:
        - (float): Total time taken in minutes for the shortest path.
        - (list): Shortest path in longitude and latitude coordinates.
        """
        self._generate_graph() #generate graph
        #calculate shortest path using dijkstras
        total_time_seconds, path_indices = self.shortest_path(self.start_point, self.end_point)
        total_time_min = total_time_seconds/60 #change seconds to min
        path_long_lat = self._convert_path_to_long_lat(path_indices) #make the path in long/lat
        return total_time_min, path_long_lat



