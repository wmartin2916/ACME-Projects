# exceptions_fileIO.py
"""Python Essentials: Exceptions and File Input/Output.
Will Martin
Section 2
10/2/24
"""

from random import choice


# Problem 1
def arithmagic():
    """
    Takes in user input to perform a magic trick and prints the result.
    Verifies the user's input at each step and raises a
    ValueError with an informative error message if any of the following occur:

    The first number step_1 is not a 3-digit number.
    The first number's first and last digits differ by less than $2$.
    The second number step_2 is not the reverse of the first number.
    The third number step_3 is not the positive difference of the first two numbers.
    The fourth number step_4 is not the reverse of the third number.
    """

    step_1 = input("Enter a 3-digit number where the first and last "
                                           "digits differ by 2 or more: ")
    if not len(step_1) == 3: #check to see if it is a 3 digit number
        raise ValueError("Must be a 3-digit number") #raise error if not
    if abs(int(step_1[0])-int(step_1[2])) < 2: #check to see if the difference is greater than 2
        raise ValueError("First and last terms must differ by 2 or more")
    
    step_2 = input("Enter the reverse of the first number, obtained "
                                              "by reading it backwards: ")
    if step_2 != step_1[::-1]: #checks to see if the inputted string is a reverse of the previous string
        raise ValueError("The second input must be the reverse of the first")
    
    step_3 = input("Enter the positive difference of these numbers: ")
    if int(step_3) != abs(int(step_2)-int(step_1)): #checks to see if the positive difference is entered
        raise ValueError("Third entry must be the positive difference between step 1 and 2")
    
    step_4 = input("Enter the reverse of the previous result: ")
    if step_4 != step_3[::-1]: #Again checks to see if strin 4 is the reverse of string 3
        raise ValueError("The fourth input must be the reverse of the third")
    
    print(str(step_3), "+", str(step_4), "= 1089 (ta-da!)")


# Problem 2
def random_walk(max_iters=1e12):
    """
    If the user raises a KeyboardInterrupt by pressing ctrl+c while the
    program is running, the function should catch the exception and
    print "Process interrupted at iteration $i$".
    If no KeyboardInterrupt is raised, print "Process completed".

    Return walk.
    """

    walk = 0
    directions = [1, -1]
    try: #begins the try block
        for i in range(int(max_iters)):
            walk += choice(directions)
    except KeyboardInterrupt: #interrupts the block if a keyboardinterrupt is called
        print(f"Process interrupted at iteration {i}")
    finally: #tells the try block to return
        return walk


# Problems 3 and 4: Write a 'ContentFilter' class.
class ContentFilter(object):
    """Class for reading in file

    Attributes:
        filename (str): The name of the file
        contents (str): the contents of the file

    """
    # Problem 3
    def __init__(self, filename):
        """ Read from the specified file. If the filename is invalid, prompt
        the user until a valid filename is given.
        """
        self.filename = filename #sets filename to a variable
        self.contents = '' #sets contents to a variable

        while True:
            try: #begins a try block
                with open(self.filename, 'r') as file: #read in the file
                    self.contents = file.read() #set the contents of the file to the content variable
                break
            except (FileNotFoundError, TypeError, OSError): #check the three possible errors
                self.filename = input("Valid filename required") #asks for a valid filename

 # Problem 4 ---------------------------------------------------------------
    def check_mode(self, mode):
        """ Raise a ValueError if the mode is invalid. """
        if mode not in ['w', 'x', 'a']: #checks to see if the mode is valid
            raise ValueError("Please use an valid mode") #raises a value error if not

    def uniform(self, outfile, mode='w', case='upper'):
        """ Write the data to the outfile with uniform case. Include a
        keyword argument case that defaults to "upper". If case="upper", write
        the data in upper case. If case="lower", write the data in lower case.
        If case is not one of these two values, raise a ValueError. """

        self.check_mode(mode) #runs the check_mode function
        if case not in ['upper', 'lower']: #checks to see if the case is valid
            raise ValueError("The case is invalid.") #raises a value error if not
        if case == 'lower':
            data = self.contents.lower() #converts to lower case
        if case == 'upper':
            data = self.contents.upper() #converts to upper case
        
        with open(outfile, mode) as output: # opens the file
            output.write(data) #writes the manipulated data into the outfile

    def reverse(self, outfile, mode='w', unit='line'):
        """ Write the data to the outfile in reverse order. Include a
        keyword argument unit that defaults to "line". If unit="word", reverse
        the ordering of the words in each line, but write the lines in the same
        order as the original file. If units="line", reverse the ordering of the
        lines, but do not change the ordering of the words on each individual
        line. If unit is not one of these two values, raise a ValueError. """
        self.check_mode(mode) #calls the check_mode function
        if unit not in ['line', 'word']: #checks to see if the unit passed in is valid and raises a value error if not
            raise ValueError("please use correct unit")
        
        lines = self.content.splitlines() #splits lines apart

        if unit == 'line': #checks if the unit is line and then reverses the lines if so
            data = '\n'.join(lines[::-1])
        else: 
            data = '\n'.join([' '.join(line.split()[::-1]) for line in lines]) #if the unit is word it reverses the order of the words

        with open(outfile, mode) as file:
            file.write(data) #writes the maniuplated data to the outfile

    def transpose(self, outfile, mode='w'):
        """ Write a transposed version of the data to the outfile. That is, write
        the first word of each line of the data to the first line of the new file,
        the second word of each line of the data to the second line of the new
        file, and so on. Viewed as a matrix of words, the rows of the input file
        then become the columns of the output file, and viceversa. You may assume
        that there are an equal number of words on each line of the input file. """
        self.check_mode(mode) #runs the check_mode function

        lines = self.contents.splitlines() #splits the data into lines
        wpl = [line.split() for line in lines] #splits the lines into words per line
        T = list(zip(*wpl)) #transposes the list
        data = '\n'.join([' '.join(words) for words in T]) #joins the data back together after being split

        with open(outfile, mode) as file:
            file.write(data) #writes manipulated data to the outfile



    def __str__(self):
        """ Printing a ContentFilter object yields the following output:

        Source file:            <filename>
        Total characters:       <The total number of characters in file>
        Alphabetic characters:  <The number of letters>
        Numerical characters:   <The number of digits>
        Whitespace characters:  <The number of spaces, tabs, and newlines>
        Number of lines:        <The number of lines>
        """
        #sets the variables equal to the requested values
        characters = len(self.contents)
        alphabetic = sum(c.isalpha() for c in self.contents)
        numeric = sum(c.isdigit() for c in self.contents)
        w_space = sum(c.isspace() for c in self.contents)
        total_lines = len(self.contents.splitlines())
        #prints out the variables in f strings formatted as desired
        return (f"Source file:\t\t\t{self.filename}\n"
                f"Total characters:\t\t\t{self.characters}\n"
                f"Alphabetic characters:\t\t\t{self.alphabetic}\n"
                f"Numerical characters:\t\t\t{self.numeric}\n"
                f"Whitespace characters:\t\t\t{self.w_space}\n"
                f"Number of lines:\t\t\t{self.total_lines}\n")