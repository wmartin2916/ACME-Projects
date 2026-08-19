"""
Information Theory Lab

Will Martin
Section 2
10/7/2025
"""

import numpy as np
import wordle

# Problem 1
def get_guess_result(guess, true_word):
    """
    Returns an array containing the result of a guess, with the return values as follows:
        2 - correct location of the letter
        1 - incorrect location but present in word
        0 - not present in word
    For example, if the secret word is "boxed" and the provided guess is "excel", the
    function should return [0,1,0,2,0].

    Arguments:
        guess (string) - the guess being made
        true_word (string) - the secret word
    Returns:
        result (list of integers) - the result of the guess, as described above
    """
    # Initialize the guess and true word
    guess = guess.lower().strip()
    true_word = true_word.lower().strip()
    # Make sure they're 5 characters
    assert len(guess) == len(true_word) == 5
    result = [0]*5
    remaining = list(true_word)

    # Mark the greens:
    for i in range(5):
        if guess[i] == true_word[i]:
            result[i] = 2
            remaining[i] = None # Use this letter up

    # Mark yellows:
    for i in range(5):
        if result[i] == 0 and guess[i] in remaining:
            result[i] = 1
            # Use the first occurrence
            remaining[remaining.index(guess[i])] = None

    return result



# Helper function
def load_words(filen):
    """
    Loads all of the words from the given file, ensuring that they
    are formatted correctly.
    """
    with open(filen, 'r') as file:
        # Get all 5-letter words
        words = [line.strip() for line in file.readlines() if len(line.strip()) == 5]
    return words

# Problem 2
def compute_highest_entropy(all_guess_results, allowed_guesses):
    """
    Compute the entropy of each allowed guess.

    Arguments:
        all_guess_results ((n,m) ndarray) - the array found in
            all_guess_results.npy, containing the results of each
            guess for each secret word, where n is the the number
            of allowed guesses and m is number of possible secret words.
        allowed_guesses (list of strings) - list of the allowed guesses
    Returns:
        (string) The highest-entropy guess
    """
    # Find how many guesses and words
    n_guesses, n_words = all_guess_results.shape
    # Initialize a vector of entropies
    entropies = np.zeros(n_guesses)
    # Iterate through each guess
    for i in range(n_guesses):
        codes = all_guess_results[i, :]
        counts = np.bincount(codes, minlength=3**5)
        probs = counts[counts > 0] / n_words            # Calculate probabilities
        entropies[i] = -(probs * np.log2(probs)).sum()  # Calculate entropies
    best_idx = np.argmax(entropies)                     # Find the highest entropy and return it
    return allowed_guesses[best_idx]


# Problem 3
def filter_words(all_guess_results, allowed_guesses, possible_secret_words, guess, result):
    """
    Create a function that filters the list of possible words after making a guess.
    Since we already have an array of the result of all guesses for all possible words,
    we will use this array instead of recomputing the results.

    Return a filtered list of possible words that are still possible after
    knowing the result of a guess. Also return a filtered version of the array
    of all guess results that only contains the results for the secret words
    still possible after making the guess. This array will be used to compute
    the entropies for making the next guess.

    Arguments:
        all_guess_results (2-D ndarray)
            The array found in all_guess_results.npy,
            containing the result of making any allowed
            guess for any possible secret word
        allowed_guesses (list of str)
            The list of words we are allowed to guess
        possible_secret_words (list of str)
            The list of possible secret words
        guess (str)
            The guess we made
        result (tuple of int)
            The result of the guess
    Returns:
        (list of str) The filtered list of possible secret words
        (2-D ndarray) The filtered array of guess results
    """
    # Encode the result to an integer from a list
    code_val = sum(r * (3 ** i) for i, r in enumerate(result))
    # Find the guess index
    guess_idx = allowed_guesses.index(guess)
    # Create a mask for matched codes
    mask = all_guess_results[guess_idx, :] == code_val
    # Filter the lists of results and words by using the mask
    filtered_words = np.array(possible_secret_words)[mask].tolist()
    filtered_results = all_guess_results[:, mask]
    # Return the filtered results and words
    return filtered_words, filtered_results



# Problem 4
def play_game_naive(game, all_guess_results, possible_secret_words, allowed_guesses, word=None, display=False):
    """
    Plays a game of Wordle using the strategy of making guesses at random.

    Return how many guesses were used.

    Arguments:
        game (wordle.WordleGame)
            the Wordle game object
        all_guess_results ((n,m) ndarray)
            The array found in all_guess_results.npy,
            containing the result of making any allowed
            guess for any possible secret word
        possible_secret_words (list of str)
            list of possible secret words
        allowed_guesses (list of str)
            list of allowed guesses

        word (optional)
            If not None, this is the secret word; can be used for testing.
        display (bool)
            If true, output will be printed to the terminal by the game.
    Returns:
        (int) Number of guesses made
    """
    # Initialize the game
    game.start_game(word=word, display=display)

    # Make copies of the results and words
    current_w = possible_secret_words
    current_r = all_guess_results

    # Play the game
    while not game.is_finished():
        # Guess last available
        if len(current_w) == 1:
            guess = current_w[0]
        else:
        # Choose any of the allowed guesses at random
            guess = np.random.choice(allowed_guesses)
        # make the guess
        result, _ = game.make_guess(guess)
        # Filter the remaining possibilities using the problem 3
        current_w, current_r = filter_words(current_r, allowed_guesses, current_w, guess, result)
    return game.guess_ct


# Problem 5
def play_game_entropy(game, all_guess_results, possible_secret_words, allowed_guesses, word=None, display=False):
    """
    Plays a game of Wordle using the strategy of guessing the maximum-entropy guess.

    Return how many guesses were used.

    Arguments:
        game (wordle.WordleGame)
            the Wordle game object
        all_guess_results ((n,m) ndarray)
            The array found in all_guess_results.npy,
            containing the result of making any allowed
            guess for any possible secret word
        possible_secret_words (list of str)
            list of possible secret words
        allowed_guesses (list of str)
            list of allowed guesses

        word (optional)
            If not None, this is the secret word; can be used for testing.
        display (bool)
            If true, output will be printed to the terminal by the game.
    Returns:
        (int) Number of guesses made
    """
    # Initialize the game
    game.start_game(word=word, display=display)

    # Make copies
    current_w = possible_secret_words
    current_r = all_guess_results

    # Play the game
    while not game.is_finished():
        # If only one remaining:
        if len(current_w) == 1:
            guess = current_w[0]
        else:
            # Find the entropies
            # Initialize dimensions and array
            m = len(current_w)
            n_guesses = len(allowed_guesses)
            entropies = np.zeros(n_guesses)
            # Iterate through guesses:
            for i in range(n_guesses):
                codes = current_r[i, :]     # Codes for this guess
                counts = np.bincount(codes, minlength=3**5)
                counts = counts[counts > 0] # filter out 0s
                p = counts / m
                entropies[i] = -(p * np.log2(p)).sum()
            # Find the highest entropy guess
            guess = allowed_guesses[np.argmax(entropies)]
        # Play this guess
        result, _ = game.make_guess(guess)
        # Filter using problem 3:
        current_w, current_r = filter_words(current_r, allowed_guesses, current_w, guess, result)
    # Return number of guesses made
    return game.guess_ct




# Problem 6
def compare_algorithms(all_guess_results, possible_secret_words, allowed_guesses, n=20):
    """
    Compare the algorithms created in Problems 5 and 6. Play n games with each
    algorithm. Return the mean number of guesses the algorithms from
    problems 5 and 6 needed to guess the secret word, in that order.


    Arguments:
        all_guess_results ((n,m) ndarray)
            The array found in all_guess_results.npy,
            containing the result of making any allowed
            guess for any possible secret word
        possible_secret_words (list of str)
            list of possible secret words
        allowed_guesses (list of str)
            list of allowed guesses
        n (int)
            Number of games to run
    Returns:
        (float) - average number of guesses needed by naive algorithm
        (float) - average number of guesses needed by entropy algorithm
    """
    # Start game
    game = wordle.WordleGame()
    np.random.seed(0)
    # Initialize counts
    naive_counts = []
    entropy_counts = []
    for _ in range(n):
        # Choose a secret word at random
        secret = np.random.choice(possible_secret_words)
        # Run the naive strategy
        naive_ct = play_game_naive(game, all_guess_results, possible_secret_words, allowed_guesses, word=secret, display=False)
        # Update the count
        naive_counts.append(naive_ct)
        # Run the entropy strategy
        entropy_ct = play_game_entropy(game, all_guess_results, possible_secret_words, allowed_guesses, word=secret, display=False)
        # Update the count
        entropy_counts.append(entropy_ct)
    # Compute the averages:
    avg_n = np.mean(naive_counts)
    avg_e = np.mean(entropy_counts)
    return avg_n, avg_e

if __name__ == '__main__':
    allowed = wordle.load_words('allowed_guesses.txt')
    possible = wordle.load_words('possible_secret_words.txt')
    results = np.load('all_guess_results.npy')
    game = wordle.WordleGame()
    print(play_game_naive(game, results, possible, allowed, word="train", display=True))
    print(play_game_entropy(game, results, possible, allowed, word="train", display=True))
    print(compare_algorithms(results, possible, allowed, n=10))

