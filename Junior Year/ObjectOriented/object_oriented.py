# object_oriented.py
"""Python Essentials: Object Oriented Programming.
Will Martin
Section 2
9/19/2024
"""

import math as math


class Backpack:
    """A Backpack object class. Has a name and a list of contents.

    Attributes:
        name (str): the name of the backpack's owner.
        contents (list): the contents of the backpack.
    """

    # Problem 1: Modify __init__() and put(), and write dump().
    def __init__(self, name, color, max_size):
        """Set the name and initialize an empty list of contents.

        Parameters:
            name (str): the name of the backpack's owner.
            color (str): color of the backpack.
            max_size (int): max amount of items that fit in the bag
        """
        self.name = name
        self.contents = []
        self.color = color
        self.max_size = max_size

    def put(self, item):
        """Add an item to the backpack's list of contents."""
        if len(self.contents) < self.max_size:
            self.contents.append(item)
        else:
            print(f'No Room!')

    def dump(self):
        """Removes all items from the backpack"""
        self.contents = []

    def take(self, item):
        """Remove an item from the backpack's list of contents."""
        self.contents.remove(item)

    # Magic Methods -----------------------------------------------------------

    # Problem 3: Write __eq__() and __str__().
    """Checks to see if two backpacks are equal"""
    def __eq__(self, other):
        if not isinstance(other, Backpack):
            return False
        return (self.name == other.name and
                self.color == other.color and
                len(self.contents) == len(other.contents))

    """prints put the details of the backpack"""
    def __str__(self):
        return(f"Owner\t\t{self.name}\n"
               f"Color:\t\t{self.color}\n"
               f"Size:\t\t{len(self.contents)}\n"
               f"Max Size:\t{self.max_size}\n"
               f"Contents:\t{self.contents}")

    def __add__(self, other):
        """Add the number of contents of each Backpack."""
        return len(self.contents) + len(other.contents)

    def __lt__(self, other):
        """Compare two backpacks. If 'self' has fewer contents
        than 'other', return True. Otherwise, return False.
        """
        return len(self.contents) < len(other.contents)

def test_backpack():
    testpack = Backpack("Barry", "black")       # Instantiate the object.
    if testpack.name != "Barry":                # Test an attribute.
        print("Backpack.name assigned incorrectly")
    for item in ["pencil", "pen", "paper", "computer"]:
        testpack.put(item)                      # Test a method.
    print("Contents:", testpack.contents)

# An example of inheritance. You are not required to modify this class.
class Knapsack(Backpack):
    """A Knapsack object class. Inherits from the Backpack class.
    A knapsack is smaller than a backpack and can be tied closed.

    Attributes:
        name (str): the name of the knapsack's owner.
        color (str): the color of the knapsack.
        max_size (int): the maximum number of items that can fit inside.
        contents (list): the contents of the backpack.
        closed (bool): whether or not the knapsack is tied shut.
    """
    def __init__(self, name, color):
        """Use the Backpack constructor to initialize the name, color,
        and max_size attributes. A knapsack only holds 3 item by default.

        Parameters:
            name (str): the name of the knapsack's owner.
            color (str): the color of the knapsack.
            max_size (int): the maximum number of items that can fit inside.
        """
        Backpack.__init__(self, name, color, max_size=3)
        self.closed = True

    def put(self, item):
        """If the knapsack is untied, use the Backpack.put() method."""
        if self.closed:
            print("I'm closed!")
        else:
            Backpack.put(self, item)

    def take(self, item):
        """If the knapsack is untied, use the Backpack.take() method."""
        if self.closed:
            print("I'm closed!")
        else:
            Backpack.take(self, item)

    def weight(self):
        """Calculate the weight of the knapsack by counting the length of the
        string representations of each item in the contents list.
        """
        return sum(len(str(item)) for item in self.contents)


# Problem 2: Write a 'Jetpack' class that inherits from the 'Backpack' class.
class Jetpack(Backpack): 
    """Jetpack class that inherits the Backpack class"""

    """initializes and sets default max_size to 2, creates a fuel attribute"""
    def __init__(self, name, color, max_size=2, fuel=10):
        Backpack.__init__(name, color, max_size)
        self.fuel = fuel

#creates a fly method that takes in an amount of fuel and subtracts that from the fuel"""
    def fly(self, fuel_amount):
        if self.fuel >= fuel_amount:
            self.fuel -= fuel_amount
            print(f"Remaining fuel: {self.fuel}")
        else:
            print("Not enough fuel!")

    def dump(self):
        """Empty all contents from the jetpack and empty the fuel tank."""
        Backpack.dump()  # Call the Backpack dump method to empty the jetpack
        self.fuel = 0  #Set the fuel to 0



# Problem 4: Write a 'ComplexNumber' class.

class ComplexNumber:
    """Creates a new class of complex numbers"""
    def __init__(self, real, imag):
        """Initialize the class and define the arguments"""
        self.real = real
        self.imag = imag

    def conjugate(self):
        """shows the conjugate of the complex number"""
        return ComplexNumber(self.real, -self.imag)
    
    def __str__(self):
        """returns a string version of the complex number"""
        if self.imag >= 0:
            return f"({self.real}+{self.imag}i)"
        else:
            return f"({self.real}{self.imag}i)"
        
    def __abs__(self):
        """absolute value"""
        return math.sqrt(self.real**2 + self.imag**2)
    
    def __eq__(self, other):
        """Check if args are equal"""
        if isinstance(other, ComplexNumber):
            return self.real == other.real and self.imag == other.imag
        return False
    
    def _add__(self, other):
        """Add two complex numbers"""
        return ComplexNumber(self.real + other.real, self.imag + other.imag)
        
    def __sub__(self, other):
        """Subtract two complex numbers"""
        return ComplexNumber(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other):
        """Multiply two complex numbers."""
        real = self.real * other.real - self.imag * other.imag
        imag = self.real * other.imag + self.imag * other.real
        return ComplexNumber(real, imag)

    def __truediv__(self, other):
        """Divide two complex numbers."""
        denominator = other.real**2 + other.imag**2
        real = (self.real * other.real + self.imag * other.imag) / denominator
        imag = (self.imag * other.real - self.real * other.imag) / denominator
        return ComplexNumber(real, imag)

def test_ComplexNumber(a, b):
    py_cnum, my_cnum = complex(a, b), ComplexNumber(a, b)

    # Validate the constructor.
    if my_cnum.real != a or my_cnum.imag != b:
        print("__init__() set self.real and self.imag incorrectly")

    # Validate conjugate() by checking the new number's imag attribute.
    if py_cnum.conjugate().imag != my_cnum.conjugate().imag:
        print("conjugate() failed for", py_cnum)

    # Validate __str__().
    if str(py_cnum) != str(my_cnum):
        print("__str__() failed for", py_cnum)
    # ...
        
if __name__ == '__main__':
    test = Backpack('will', 'green', 7)
    print(test.name)
    test.put('pencil')
    test2 = Backpack('will2', 'red', 5)
    test2.put('laptop')
    print( test + test2)