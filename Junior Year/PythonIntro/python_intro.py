# python_intro.py
"""Python Essentials: Introduction to Python.
Will Martin
Section 2
9/10/24
"""


# Problem 1 (write code below)
'''if __name__ == "__main__":
    print("Hello, world!")   
    sphere_volume(1)'''


# Problem 2
def sphere_volume(r):
    V = (4/3)*(3.14159)*(r**3) #finds the volume of a sphere
    return V #returns the volume


# Problem 3
def isolate(a, b, c, d, e):
    print(a,b,c, sep='     ',end=' ') #separates the first 3 terms by 5 spaces,
    print(d,e)                         # separates the last 2 terms by 2 spaces.


# Problem 4
def first_half(my_string):
    
    n = (len(my_string)) // 2 # uses floor division to find the halfway , if is odd it doesnt include the middle term
    return my_string[:n]


def backward(my_string):
    
    backward_string = my_string[::-1] #iterates through the string and backwards and sets it to a new string
    return(backward_string)


# Problem 5
def list_ops():
    ops = ['bear','ant','cat','dog']
    ops.append("eagle") #adds eagle
    ops[2] = "fox" #cat to fox
    ops.pop(1) #omits ant
    ops = sorted(ops, reverse=True) #sorts it reverse alphabetically
    n = ops.index("eagle") #locates the index of "eagle"
    ops[n] = "hawk" #switches eagle to hawk
    ops[-1] += "hunter" #appends hunter to the last term
    return ops


# Problem 6
def pig_latin(word):
    if word[0] in "aeiou": #if the initial letter is a vowel
        word += "hay" #appends "hay to the word"
    else:  #if first is a consonant
        letter = word[0]
        word = word[1:]  #omits first letter
        word += letter #adds first letter to the end
        word += "ay" #adds ay after
    return word



palen = []
# Problem 7
def palindrome():
    for i in range(100, 1000): #iterates from 100-999
        for j in range(100, 1000): #again
            product = str(i*j) #multiplies each 3 digit number by each 3 digit number
            if product == product[::-1]: # checks if the product is a palendrome
                palen.append(product)     # adds it to a list if it is
    return max(map(int, palen)) #locates the largest palendrome
        



# Problem 8
def alt_harmonic(n):
    sum([((-1)**(n+1))/n for n in range(1,n+1)]) # defines the alt harmonic sequence and calculates its sum to the 500,000th term



if __name__ == "__main__":
    print("Hello, world!") 

    