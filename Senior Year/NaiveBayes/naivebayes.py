"""Volume 3: Naive Bayes Classifiers."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

class NaiveBayesFilter(ClassifierMixin):
    '''
    A Naive Bayes Classifier that sorts messages into spam or ham.
    '''
    # Initialize class
    def __init__(self):
        # Prior probabilities
        self.prob_spam = None
        self.prob_ham = None
        # Conditional probabilities
        self.spam_probs = {}
        self.ham_probs = {}
        # Vocabulary
        self.words = set()

    def fit(self, X, y):
        '''
        Compute the values P(C=Ham), P(C=Spam), and P(x_i|C) to fit the model.

        Parameters:
            X (pd.Series): training data
            y (pd.Series): training labels
        '''
        # prior probabilities
        n_samples = len(y)
        n_spam = (y == 'spam').sum()
        n_ham = (y == 'ham').sum()
        self.p_spam = n_spam / n_samples
        self.p_ham = n_ham / n_samples
        # split into words for spam and ham
        spam_messages = X[y == 'spam']
        ham_messages = X[y == 'ham']
        # count occurences
        spam_word_counts = {}
        ham_word_counts = {}
        total_spam_words = 0
        total_ham_words = 0
        # process
        for message in spam_messages:
            words = message.split() 
            total_spam_words += len(words)
            for word in words:
                spam_word_counts[word] = spam_word_counts.get(word, 0) + 1
        # process ham messages
        for message in ham_messages:
            words = message.split()  
            total_ham_words += len(words)
            for word in words:
                ham_word_counts[word] = ham_word_counts.get(word, 0) + 1
        # build vocab
        vocabulary = set(spam_word_counts.keys()) | set(ham_word_counts.keys())
        # calculate conditional probabilities
        self.spam_probs = {}
        self.ham_probs = {}
        for word in vocabulary:
            # spam probabilities
            count_in_spam = spam_word_counts.get(word, 0)
            self.spam_probs[word] = (count_in_spam + 1) / (total_spam_words + 2)
            # ham probabilities
            count_in_ham = ham_word_counts.get(word, 0)
            self.ham_probs[word] = (count_in_ham + 1) / (total_ham_words + 2)
        return self

    # Problem 2
    def predict_proba(self, X):
        '''
        Find ln(P(C=k,x)) for each x in X and for each class.

        Parameters:
            X (pd.Series)(N,): messages to classify

        Return:
            (ndarray)(N,2): Log probability each message is ham or spam.
                Column 0 is ham, column 1 is spam.
        '''
        # Set up the out array
        out = np.zeros((len(X), 2), dtype=float)
        # Compute the log prob
        logp_unknown = np.log(.5)
        lph = np.log(self.prob_ham)
        lps = np.log(self.prob_spam)
        for i, msg in enumerate(X):
            tokens = msg.split()
            # Start with the log priors
            log_ham = lph
            log_spam = lps
            # Add the contributions from each word
            for word in tokens:
                if word in self.ham_probs:
                    log_prob_ham += np.log(self.ham_probs[word])
                else:
                    log_prob_ham += logp_unknown
                
                if word in self.spam_probs:
                    log_prob_spam += np.log(self.spam_probs[word])
                else:
                    log_prob_spam += logp_unknown
            
            out[i, 0] = log_prob_ham   
            out[i, 1] = log_prob_spam  
        
        return out

        
    # Problem 3
    def predict(self, X):
        '''
        Predict the labels of each row in X, using self.predict_proba().
        The label will be a string that is either 'spam' or 'ham'.

        Parameters:
            X (pd.Series)(N,): messages to classify

        Return:
            (ndarray)(N,): label for each message
        '''
        logp = self.predict_proba(X)
        # Make the predictions
        return np.where(logp[:, 1] > logp[:, 0], 'spam', 'ham')
    
def prob4(filename = 'sms_spam_collection.csv'):
    """
    Create a train-test split and use it to train a NaiveBayesFilter.
    Predict the labels of the test set.
    
    Compute and return the following two values as a tuple (float, float):
     - What proportion of the spam messages in the test set were correctly identified by the classifier?
     - What proportion of the ham messages were incorrectly identified?
    """
    # Read in dat
    df = pd.read_csv(filename)
    X = df['Message']
    y = df['Label']
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    # Train the Filter
    nb = NaiveBayesFilter()
    nb.fit(X_train, y_train)
    # Predict labels
    y_pred = nb.predict(X_test)
    y_test = y_test.values
    # Create spam mask
    spam_mask = (y_test == 'spam')
    spam_correct = (y_pred[spam_mask] == 'spam')
    prop_spam_correct = spam_correct.mean() 
    # Create ham mask
    ham_mask = (y_test == 'ham')
    ham_incorrect = (y_pred[ham_mask] == 'spam')
    prop_ham_incorrect = ham_incorrect.mean()

    return (prop_spam_correct, prop_ham_incorrect)



# Problem 5
class PoissonBayesFilter(ClassifierMixin):
    '''
    A Naive Bayes Classifier that sorts messages in to spam or ham.
    This classifier assumes that words are distributed like
    Poisson random variables.
    '''
    # Initialize
    def __init__(self):
        self.prob_ham = None
        self.prob_spam = None
        # Set up rates
        self.ham_rates = {}
        self.spam_rates = {}
        # Set up Vocab
        self.words = set()
        # Total # of tokens
        self.N_ham = None
        self.N_spam = None

    def fit(self, X, y):
        '''
        Compute the values P(C=Ham), P(C=Spam), and r_{i,k} to fit the model.

        Parameters:
            X (pd.Series): training data
            y (pd.Series): training labels
        '''
        nmess = len(y)
        label_counts = y.value_counts()

        nham = int(label_counts.get('ham', 0))
        nspam = int(label_counts.get('spam', 0))

        self.prob_ham = nham / nmess
        self.prob_spam = nspam / nmess
        # Set up counts
        ham_counts = {}
        spam_counts = {}
        for msg, label in zip(X.astype(str), y):
            tokens = msg.split()
            if label == 'ham':
                for w in tokens:
                    ham_counts[w] = ham_counts.get(w, 0) + 1
            else: 
                for w in tokens:
                    spam_counts[w] = spam_counts.get(w, 0) + 1
        # Union for vocab
        self.words = set(ham_counts.keys()) | set(spam_counts.keys())
        # Total tokens
        self.N_ham = sum(ham_counts.values())
        self.N_spam = sum(spam_counts.values())
        # Find rates
        self.ham_rates = {}
        self.spam_rates = {}
        for w in self.words:
            ch = ham_counts.get(w, 0)
            cs = spam_counts.get(w, 0)
            self.ham_rates[w] = (ch + 1) / (self.N_ham + 2)
            self.spam_rates[w] = (cs + 1) / (self.N_spam + 2)
        return self

    def predict_proba(self, X):
        '''
        Find ln(P(C=k,x)) for each x in X and for each class.

        Parameters:
            X (pd.Series)(N,): messages to classify

        Return:
            (ndarray)(N,2): Log probability each message is ham or spam.
                Column 0 is ham, column 1 is spam.
        '''
        # Set up output array
        out = np.zeros((len(X), 2), dtype=float)
        # Find log priors
        lph = np.log(self.prob_ham)
        lps = np.log(self.prob_spam)
        # fallback rates
        r_unknown_h = 1 / (self.N_ham + 2)
        r_unknown_s = 1 / (self.N_spam + 2)
        # iterate through messages in order
        for i, msg in enumerate(X.astype(str)):
            tokens = msg.split()
            n = len(tokens)
            # Unique words and counts
            uniq, cnts = np.unique(tokens, return_counts=True)
            logp_ham = lph
            logp_spam = lps
            # Add the word contributions
            for w, c in zip(uniq, cnts):
                rh = self.ham_rates.get(w, r_unknown_h)
                rs = self.spam_rates.get(w, r_unknown_s)
                lam_h = rh * n
                lam_s = rs * n
                logp_ham += stats.poisson.logpmf(c, lam_h)
                logp_spam += stats.poisson.logpmf(c, lam_s)
            # Update out array
            out[i, 0] = logp_ham
            out[i, 1] = logp_spam
        return out


    def predict(self, X):
        '''
        Predict the labels of each row in X, using self.predict_proba().
        The label will be a string that is either 'spam' or 'ham'.

        Parameters:
            X (pd.Series)(N,): messages to classify

        Return:
            (ndarray)(N,): label for each message
        '''
        logp = self.predict_proba(X)
        return np.where(logp[:, 1] > logp[:, 0], 'spam', 'ham')
    

def prob6(filename = 'sms_spam_collection.csv'):
    """
    Create a train-test split and use it to train a PoissonBayesFilter.
    Predict the labels of the test set.
    
    Compute and return the following two values as a tuple (float, float):
     - What proportion of the spam messages in the test set were correctly identified by the classifier?
     - What proportion of the ham messages were incorrectly identified?
    """
    # Read in data
    df = pd.read_csv(filename)
    X = df['Message']
    y = df['Label']
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    # Train poisson model and predict
    pb = PoissonBayesFilter()
    pb.fit(X_train, y_train)
    y_pred = pb.predict(X_test)
    y_test = y_test.values
    # Create masks
    ham_mask = (y_test == 'ham')
    spam_mask = (y_test == 'spam')
    # Proportions
    s_correct = (y_pred[spam_mask] == 'spam').mean()
    h_incorrect = (y_pred[ham_mask] == 'spam').mean()
    return (s_correct, h_incorrect)


# Problem 7
def sklearn_naive_bayes(X_train, y_train, X_test):
    '''
    Use sklearn's methods to transform X_train and X_test, create a
    naïve Bayes filter, and classify the provided test set.

    Parameters:
        X_train (pandas.Series): messages to train on
        y_train (pandas.Series): labels for X_train
        X_test  (pandas.Series): messages to classify

    Returns:
        (ndarray): classification of X_test
    '''
    # Vectorizer
    vectorizer = CountVectorizer()
    # fit transform
    X_train_counts = vectorizer.fit_transform(X_train)

    # Fit the Multinomial Naive Bayes Model
    clf = MultinomialNB()
    clf.fit(X_train_counts, y_train)
    # Transform with same vocabulary
    X_test_counts = vectorizer.transform(X_test)
    # Predict
    pred = clf.predict(X_test_counts)
    return pred

if __name__ == '__main__':

    filename = "sms_spam_collection.csv"
    df = pd.read_csv(filename)
    X = df['Message']
    y = ['Label']

    # Prob 4:
    p4_spam_correct, p4_ham_incorrect = prob4(filename)
    print(f"Spam correctly identified: {p4_spam_correct}")
    print(f"Ham incorrectly identified: {p4_ham_incorrect}")

    # Prob 6:
    p6_spam_correct, p6_ham_incorrect = prob6(filename)
    print(f"Spam correctly identified: {p6_spam_correct}")
    print(f"Ham incorrectly identified: {p6_ham_incorrect}")
    print("model accuracy comparison")
    X_series = df["Message"].astype(str)
    y_series = df["Label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X_series, y_series)
    nb = NaiveBayesFilter()
    nb.fit(X_train, y_train)
    nb_preds = nb.predict(X_test)
    pb = PoissonBayesFilter()
    pb.fit(X_train, y_train)
    pb_preds = pb.predict(X_test)
    nb_acc = (nb_preds == y_test.values).mean()
    pb_acc = (pb_preds == y_test.values).mean()
    print(f"NaiveBayesFilter accuracy:  {nb_acc}")
    print(f"PoissonBayesFilter accuracy: {pb_acc}")

    # Prob 7
    sk_preds = sklearn_naive_bayes(X_train, y_train, X_test)
    sk_acc = (sk_preds == y_test.values).mean()
    print(f"Sklearn MultinomialNB accuracy: {sk_acc}")
    print("Sample predictions:")
    for i in range(5):
        print("Message:", X_test.iloc[i][:60], "...")
        print(" True label:", y_test.iloc[i])
        print(" NB prediction:", nb_preds[i])
        print(" Poisson prediction:", pb_preds[i])
        print(" Sklearn prediction:", sk_preds[i], '\n')
