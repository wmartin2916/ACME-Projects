# standard_library.py
"""Python Essentials: The Standard Library.
Will Martin
Section 2
9/12/24
"""

from math import sqrt
import itertools as it
import calculator as calc

# Problem 1
def prob1(L):
    minimum = min(L) # min of the lsit
    maximum = max(L) # max of the list
    average = (sum(L)/len(L)) # avg of the list
    return minimum, maximum, average #returns the min, max, avg in order



# Problem 2
def prob2():
    ten = 10
    number = ten #reassings the name
    number = 15 #reassigns the value
    print(ten == number) # checks if it is mutable
    #print('integers are not mutable')

    string = "hello"
    word = string #changes name
    word += 'l' #changes value
    print(string == word)
    #print('strings are not mutable')

    lst = ['a', 'b', 'c', 'd']
    letters = lst #changes name
    letters[1] = 'c' #cahnges value
    print(lst == letters)
    #print('lists are mutable')

    tup = ('bruh',[1,2,3])
    two_lsts = tup # changes name
    two_lsts += (1,) # changes value
    print(two_lsts)
    print(tup == two_lsts) #checks if mutable
    #print('tuples are not mutable')

    s = set(['a', 'b', 'c', 'd'])
    yay = s #changes name
    yay.add('e') # changes value
    print(s == yay) # checks if mutable
    #print('sets are mutable')

    print('objects that are mutable: lists, sets')
    print('objects that are not mutable: integers, strings, tuples')

# Problem 3
def hypot(a, b):
    from calculator import sum, product, sqrt #imports the functions created in the calculator.py file
    a2 = calc.product(a,a) #computes the product of a with a
    b2 = calc.product(b,b) #same thing with b
    total = calc.sum(a2,b2) # adds a^2 and b^2
    hypotenuse = calc.sqrt(total) #square roots the value to get the hypotenuse
    return hypotenuse


# Problem 4
def power_set(A):
    power_set = []
    for i in range(len(A)+1): #for range in the set of A + 1
        combos = (list(it.combinations(A, i))) #creates the list of combinations
        for j in combos: #iterates through 
            power_set.append(set(j)) #appends the combos to the power set
    return power_set


# Problem 5: Implement shut the box.
def shut_the_box(player, timelimit):
    import box 
    import time
    import sys
    import random as r

    if len(sys.argv) != 3: #checks to see if the arguments are correct
        return
    numbers = [1,2,3,4,5,6,7,8,9] #create the set of numbers
    start = float(time.time()) #initialize the time

    while len(numbers) > 0: #checks to see if there are numbers left in the list
        if time.time() - start >= float(timelimit): #checks if there is time remaining
            print('Game Over!')
            break
        
        print(f'Numbers left: {numbers}') #shows the numbers remaining
        if sum(numbers) <= 6: #rolls 1 dice if needed
            roll = r.randint(1,6)
        else:
            roll = r.randint(1,6) + r.randint(1,6) #rolls both die if needed
        print(f'Roll: {roll}')
        if not box.isvalid(roll, numbers): #calls the isvalid function from box.py to check if the roll is valid
            print('Game Over!')
            break
        time_remaining = round((float(timelimit) - (time.time() - start)),2) # calculates the time remaining
        print(f'Seconds left: {time_remaining}')
        response = input('Numbers to eliminate: ') #gets an input of numbers the player would like to flip
        del_numbers = box.parse_input(response, numbers) 
        if del_numbers == []: #checks to see if the input was valid
            print('Invalid Input')
        [numbers.remove(i) for i in del_numbers]# deletes these numbers from the list
        if numbers == []: #ends gane if there are no numbers remaining
            break
    
    score = sum(numbers) # calculates the players score
    end = time.time() #shows the end time
    time_played = round(end - start, 2) # calculates the total elapsed time playing

    print(f'Score for player {player}: {score} points')
    print(f'Time played: {time_played} seconds')

    if score == 0:
        print('Congratulations!! You shut the box')
    else:
        print("Better luck next time >:)")




if __name__ == "__main__":
    import sys
    shut_the_box(sys.argv[1], sys.argv[2])