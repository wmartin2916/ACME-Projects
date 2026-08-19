# markov_chains.py
"""Volume 2: Markov Chains.
Will Martin
Section 2
18/11/2024
"""

import numpy as np
from scipy import linalg as la

class MarkovChain:
    """A Markov chain with finitely many states.

    Attributes:
        (fill this out)
    """
    # Problem 1
    def __init__(self, A, states=None):
        """Check that A is column stochastic and construct a dictionary
        mapping a state's label to its index (the row / column of A that the
        state corresponds to). Save the transition matrix, the list of state
        labels, and the label-to-index dictionary as attributes.

        Parameters:
        A ((n,n) ndarray): the column-stochastic transition matrix for a
            Markov chain with n states.
        states (list(str)): a list of n labels corresponding to the n states.
            If not provided, the labels are the indices 0, 1, ..., n-1.

        Raises:
            ValueError: if A is not square or is not column stochastic.

        Example:
            >>> MarkovChain(np.array([[.5, .8], [.5, .2]], states=["A", "B"])
        corresponds to the Markov Chain with transition matrix
                                   from A  from B
                            to A [   .5      .8   ]
                            to B [   .5      .2   ]
        and the label-to-index dictionary is {"A":0, "B":1}.
        """
        if A.shape[0] != A.shape[1]: #check if square
            raise ValueError("Matrix must be square")
        if not np.allclose(np.sum(A, axis=0), 1):#check if column stochastic
            raise ValueError("Matrix must be column-stochastic")
        n = A.shape[0] #assign states
        if states is None:
            states = list(range(n))
        elif len(states) != n:
            raise ValueError("n must match size of A")
        #construct the dictionary
        label_to_index = {label: index for index, label in enumerate(states)}
        #initialize variables:
        self.A = A
        self.states = states
        self.label_to_index = label_to_index
        

    # Problem 2
    def transition(self, state):
        """Transition to a new state by making a random draw from the outgoing
        probabilities of the state with the specified label.

        Parameters:
            state (str): the label for the current state.

        Returns:
            (str): the label of the state to transitioned to.
        """
        if not state in self.label_to_index: #make sure the state is valid
            raise ValueError(f"State {state} not valid")
        current_index = self.label_to_index[state] #get index
        prob = self.A[:, current_index] #column of transition probs
        next_index = np.argmax(np.random.multinomial(1, prob)) #randomly select next state
        return self.states[next_index]



    # Problem 3
    def walk(self, start, N):
        """Starting at the specified state, use the transition() method to
        transition from state to state N-1 times, recording the state label at
        each step.

        Parameters:
            start (str): The starting state label.

        Returns:
            (list(str)): A list of N state labels, including start.
        """
        #intialize the variables
        path = [start]
        state = start
        #Complete the transitions
        for _ in range(N - 1):
            state = self.transition(state)
            path.append(state)
        return path


    # Problem 3
    def path(self, start, stop):
        """Beginning at the start state, transition from state to state until
        arriving at the stop state, recording the state label at each step.

        Parameters:
            start (str): The starting state label.
            stop (str): The stopping state label.

        Returns:
            (list(str)): A list of state labels from start to stop.
        """
        #initialize the variables
        path = [start]
        current = start
        #complete the transitions until the stopping state
        while current != stop:
            current = self.transition(current)
            path.append(current)
        return path
        

    # Problem 4
    def steady_state(self, tol=1e-12, maxiter=40):
        """Compute the steady state of the transition matrix A.

        Parameters:
            tol (float): The convergence tolerance.
            maxiter (int): The maximum number of iterations to compute.

        Returns:
            ((n,) ndarray): The steady state distribution vector of A.

        Raises:
            ValueError: if there is no convergence within maxiter iterations.
        """
        #initialize the variables
        n = self.A.shape[0]
        x = np.random.rand(n)
        x /= np.sum(x) #normalize x

        for _ in range(maxiter): #iterate through
            x2 = self.A @ x #multiply the vector by the trans matrix
            if np.linalg.norm(x2-x, ord=1) < tol: #check if it converges
                return x2
            x = x2
        raise ValueError("Did not converge") #raise an error if it doesn't converge



class SentenceGenerator(MarkovChain):
    """A Markov-based simulator for natural language.

    Attributes:
        (fill this out)
    """
    # Problem 5
    def __init__(self, filename):
        """Read the specified file and build a transition matrix from its
        contents. You may assume that the file has one complete sentence
        written on each line.
        """
        with open(filename, 'r') as file: #read in the training set
            sentences = file.readlines() #split by sentence
        words = set() #initialize the words
        for sentence in sentences:#iterate through sentences
            words.update(sentence.strip().split())#add each word to the words set
        self.states = ['$tart'] + sorted(words) + ['$top']# add start and stop to the words while mainting order
        self.label_to_index = {state: i for i, state in enumerate(self.states)}
        n = len(self.states) #find the length of the set
        A = np.zeros((n,n)) #initialize the transition matrix
        for sentence in sentences: #iterate through the sentences
            words = sentence.strip().split()
            words = ['$tart'] + words + ['$top']
            #tokens = ['$tart'] + sentence.split() + ['$top'] #add start and stop
            for i in range(len(words) - 1): #iterate through the tokens
                x,y = words[i], words[i+1]
                A[self.label_to_index[y], self.label_to_index[x]] += 1 #up the count on the transition matrix
        stop_index = self.label_to_index['$top']
        A[stop_index, stop_index] = 1 #Transition $stop to itself
        column_sums = A.sum(axis=0) #sum the columns
        self.A = A/column_sums
        super().__init__(self.A, self.states) #initialize MarkovChain class



    # Problem 6
    def babble(self):
        """Create a random sentence using MarkovChain.path().

        Returns:
            (str): A sentence generated with the transition matrix, not
                including the labels for the $tart and $top states.

        Example:
            >>> yoda = SentenceGenerator("yoda.txt")
            >>> print(yoda.babble())
            The dark side of loss is a path as one with you.
        """
        path = self.path('$tart', '$top') #generate path fromm start to stop states
        sentence = path[1:-1] #remove the labels start and stop
        return " ".join(sentence) #join the words into a sentence structure and return

yoda = SentenceGenerator('yoda.txt')
print(yoda.babble())