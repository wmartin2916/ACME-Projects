# test_specs.py
"""Python Essentials: Unit Testing.
Will Martin
Section 2
10/1/24
"""

import specs
import pytest

def test_add(): #tests the add function
    assert specs.add(1, 3) == 4, "failed on positive integers" 
    assert specs.add(-5, -7) == -12, "failed on negative integers"
    assert specs.add(-6, 14) == 8

def test_divide(): #tests the divide function
    assert specs.divide(4, 2) == 2, "integer division"
    assert specs.divide(5, 4) == 1.25, "float division"
    with pytest.raises(ZeroDivisionError) as excinfo:
        specs.divide(4, 0)
    assert excinfo.value.args[0] == "second input cannot be zero"


# Problem 1: write a unit test for specs.smallest_factor(), then correct it.
def test_smallest_factor(): #tests the smallest factor function
    assert specs.smallest_factor(4) == 2
    assert specs.smallest_factor(9) == 3
    assert specs.smallest_factor(19) == 19
    assert specs.smallest_factor(1) == 1
    assert specs.smallest_factor(2) == 2
    assert specs.smallest_factor(3) == 3


# Problem 2: write a unit test for specs.month_length().
def test_month_length(): #tests the month length function
    assert specs.month_length("February", leap_year=False) == 28 #checks if leap year
    assert specs.month_length("February", leap_year=True) == 29 #checks if february
    assert specs.month_length("September", leap_year=False) == 30 #checks if 30 day
    assert specs.month_length("October", leap_year=False) == 31 #checsk if 31 day
    assert specs.month_length("Bruh") == None #checks if input is a month

# Problem 3: write a unit test for specs.operate().
def test_operate():# tests the operate function
    assert specs.operate(5, 3, oper='+') == 8
    assert specs.operate(5, 3, oper='-') == 2
    assert specs.operate(5, 3, oper='*') == 15
    assert specs.operate(6, 3, oper='/') == 2
    pytest.raises(TypeError, specs.operate, a=5, b=3, oper=3)
    pytest.raises(ZeroDivisionError, specs.operate, a=6, b=0, oper='/')
    pytest.raises(ValueError, specs.operate, a=5, b=3, oper='bruh')


# Problem 4: write unit tests for specs.Fraction, then correct it.
@pytest.fixture
def set_up_fractions():#sets up the fractions calling the Fraction function
    frac_1_3 = specs.Fraction(1, 3)
    frac_1_2 = specs.Fraction(1, 2)
    frac_n2_3 = specs.Fraction(-2, 3)
    return frac_1_3, frac_1_2, frac_n2_3

def test_fraction_init(set_up_fractions):#tests the initialization
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_3.numer == 1
    assert frac_1_3.denom == 3
    assert frac_1_2.numer == 1
    assert frac_1_2.denom == 2
    assert frac_n2_3.numer == -2
    assert frac_n2_3.denom == 3
    frac = specs.Fraction(30, 42)
    assert frac.numer == 5
    assert frac.denom == 7
    with pytest.raises(ZeroDivisionError):
        specs.Fraction(1, 0)


def test_fraction_str(set_up_fractions):#tests them as strings
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert str(frac_1_3) == "1/3"
    assert str(frac_1_2) == "1/2"
    assert str(frac_n2_3) == "-2/3"
    assert str(specs.Fraction(-1,2)) == "-1/2"
    assert str(specs.Fraction(0,6)) == "0"

def test_fraction_float(set_up_fractions):#tests the float returned
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert float(frac_1_3) == 1 / 3.
    assert float(frac_1_2) == .5
    assert float(frac_n2_3) == -2 / 3.
    assert float(specs.Fraction(0, 6)) == 0.0

def test_fraction_eq(set_up_fractions): # makes sure the set up is correct
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_2 == specs.Fraction(1, 2)
    assert frac_1_3 == specs.Fraction(2, 6)
    assert frac_n2_3 == specs.Fraction(8, -12)
    assert frac_1_2 == 0.5
    assert frac_1_2 != frac_1_3
    assert frac_1_3 != 0.5

def test_fraction_add(set_up_fractions): #tests fraction addition
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_3 + frac_1_2 == specs.Fraction(5,6)
    assert frac_1_3 + frac_n2_3 == specs.Fraction(-1,3)


def test_fraction_sub(set_up_fractions): #tests fraction subtraction
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_2 - frac_1_3 == specs.Fraction(1,6)
    assert frac_1_3 - frac_n2_3 == specs.Fraction(1,1)


def test_fraction_mul(set_up_fractions): #tests fraction multiplication
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_3 * frac_1_2 == specs.Fraction(1, 6)
    assert frac_1_2 * frac_n2_3 == specs.Fraction(2, -6)

def test_fraction_truediv(set_up_fractions): #tests fraction division and makes sure it isnt divided by 0
    frac_1_3, frac_1_2, frac_n2_3 = set_up_fractions
    assert frac_1_3 / frac_1_2 == specs.Fraction(2, 3)
    assert frac_1_3 / frac_n2_3 == specs.Fraction(-1, 2)
    with pytest.raises(ZeroDivisionError):
        frac_1_2 / specs.Fraction(0, 1)

# Problem 5: Write test cases for Set.
def test_is_set():
    #Test for valid set
    assert specs.is_set("1022", "1122", "1222") == True, "Test failed: valid set"
    #Test for invalid set
    assert specs.is_set("1022", "1122", "1020") == False, "Test failed: invalid set"
    #Test edge case where all digits are the same or all different
    assert specs.is_set("0000", "1111", "2222") == True, "Test failed: edge case"
    #Test case where all digits are the same for all positions
    assert specs.is_set("1111", "1111", "1111") == True, "Test failed: all same digits"
    #Test case where all digits are different for all positions
    assert specs.is_set("0120", "1201", "2012") == True, "Test failed: all different digits"

def test_count_sets():
    # Test for a valid hand with some sets
    cards = ["1022", "1122", "1222", "0000", "1111", "2222", 
             "1210", "1200", "1001", "1102", "1010", "2101"]
    assert specs.count_sets(cards) == 6

    #hand with duplicate cards (should raise ValueError)
    cards = ["1022", "1122", "1222", "0000", "1111", "2222", 
             "1210", "1210", "1001", "1102", "1010", "2101"]
    try:
        specs.count_sets(cards)
        assert False
    except ValueError as e:
        assert str(e) == "Cards must be unique"
    
    #hand with less than 12 cards (should raise ValueError)
    cards = ["1022", "1122", "1222", "0000", "1111"]
    try:
        specs.count_sets(cards)
        assert False
    except ValueError as e:
        assert str(e) == "Hand must contain exactly 12 cards"
    
    #invalid card with invalid characters (should raise ValueError)
    cards = ["1022", "1122", "1234", "0000", "1111", "2222", 
             "1210", "1200", "1001", "1102", "1010", "2101"]
    try:
        specs.count_sets(cards)
        assert False
    except ValueError as e:
        assert str(e) == "Each card must have exactly 4 digits in base 3"
