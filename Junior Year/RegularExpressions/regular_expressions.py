# regular_expressions.py
"""Volume 3: Regular Expressions.
Will Martin
Section 2
2/27/2025
"""

import re

# Problem 1
def prob1():
    """Compile and return a regular expression pattern object with the
    pattern string "python".

    Returns:
        (_sre.SRE_Pattern): a compiled regular expression pattern object.
    """
    # compile a regular expression pattern for 'python'
    exp = re.compile("python")
    # return the expression
    return exp

# Problem 2
def prob2():
    """Compile and return a regular expression pattern object that matches
    the string "^{@}(?)[%]{.}(*)[_]{&}$".

    Returns:
        (_sre.SRE_Pattern): a compiled regular expression pattern object.
    """
    # compile a regular expression pattern for '^{@}(?)[%]{.}(*)[_]{&}$'
    exp = re.compile(re.escape("^{@}(?)[%]{.}(*)[_]{&}$"))
    # return the expression
    return exp

# Problem 3
def prob3():
    """Compile and return a regular expression pattern object that matches
    the following strings (and no other strings).

        Book store          Mattress store          Grocery store
        Book supplier       Mattress supplier       Grocery supplier

    Returns:
        (_sre.SRE_Pattern): a compiled regular expression pattern object.
    """
    # compile regular expressions to match the strings
    pattern = re.compile(r"^(?:Book|Mattress|Grocery) (?:store|supplier)$")
    # return the expression
    return pattern

# Problem 4
def prob4():
    """Compile and return a regular expression pattern object that matches
    any valid Python identifier.

    Returns:
        (_sre.SRE_Pattern): a compiled regular expression pattern object.
    """
    # compile regular expression to match valid Python identifiers
    # 1. [A-Za-z_]\w* : must start w/ a letter or _
    # 2. (?:\s*=\s*(?:   : create a noncapturing group as part is optional
    # 3. \d+(?:\.\d+)?   : real numbers with optional decimal
    # 4. '[^']*'         : a string in quotes
    # 5. [A-Za-z_]\w*    : valid identifier
    exp = re.compile(r"^[A-Za-z_]\w*(?:\s*=\s*(?:\d+(?:\.\d+)?|'[^']*'|[A-Za-z_]\w*))?$")
    # return the expression
    return exp


# Problem 5
def prob5(code):
    """Use regular expressions to place colons in the appropriate spots of the
    input string, representing Python code. You may assume that every possible
    colon is missing in the input string.

    Parameters:
        code (str): a string of Python code without any colons.

    Returns:
        (str): code, but with the colons inserted in the right places.
    """
    # compile a regular expression to place colons:
    # assign the code:
    # 1. (?P<code>\s*(?:if|elif|else|for|while|try|except|finally|with|def|class)\b.*?) : finds all words that would need a colon after them
    # 2. (?P<trail>\s*) : finds whitespace and assigns it as trail
    exp = re.compile(r"^(?P<code>\s*(?:if|elif|else|for|while|try|except|finally|with|def|class)\b.*?)(?P<trail>\s*)$", re.MULTILINE)
    #return the expression
    return exp.sub(lambda x: x.group('code') + ':' + x.group('trail'), code)


# Problem 6
def prob6(filename="fake_contacts.txt"):
    """Use regular expressions to parse the data in the given file and format
    it uniformly, writing birthdays as mm/dd/yyyy and phone numbers as
    (xxx)xxx-xxxx. Construct a dictionary where the key is the name of an
    individual and the value is another dictionary containing their
    information. Each of these inner dictionaries should have the keys
    "birthday", "email", and "phone". In the case of missing data, map the key
    to None.

    Returns:
        (dict): a dictionary mapping names to a dictionary of personal info.
    """
    # initialize a dictionary:
    contacts = {}
    # compile regex for name:
    name_exp = re.compile(r'(?P<name>[A-Za-z]+(?:\s[A-Za-z]\.)?\s[A-za-z]+)')
    # compile regex for birthday. Matches as M/D/YY or MM/DD/YYYY
    bday_exp = re.compile(r'(?P<bday>(\d{1,2})/(\d{1,2})/(\d{2,4}))')
    # compile regex for email:
    email_exp = re.compile(r'(?P<email>[\w.\.-]+@[\w\.-]+\.\w+)')
    # compile regex for phone number:
    phone_exp = re.compile(r'(?P<phone>\(?(\d{3})\)?[-\s]?(\d{3})[-\s]?(\d{4}))')
    # read in the data
    with open(filename, 'r') as f:
        lines = f.readlines()
    # split into separate lines, skip if the line is empty
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # pull out names
        name_match = name_exp.search(line)
        if name_match:
            name = name_match.group('name').strip()
        # skip if there is no name
        else:
            continue
        # pull out birthdays
        bday_match = bday_exp.search(line)
        if bday_match:
            # set month, day, year by the groups
            month, day, year = bday_match.group(2), bday_match.group(3), bday_match.group(4)
            # make sure the month and days are 2 digits each
            month = month.zfill(2)
            day = day.zfill(2)
            # if the year is inputted as 2 digits, format to 4
            if len(year) == 2:
                year = "20" + year
            bday = f"{month}/{day}/{year}"
        else:
            bday = None
        # pull emails and format
        email_match = email_exp.search(line)
        email = email_match.group('email').strip() if email_match else None
        # pull phone numbers
        phone_match = phone_exp.search(line)
        if phone_match:
            area, first3, last4 = phone_match.group(2), phone_match.group(3), phone_match.group(4)
            phone = f"({area}){first3}-{last4}"
        else:
            phone = None
        # append the info to the dictionary:
        contacts[name] = {"birthday": bday, "email": email, "phone": phone}
    # return the dictionary
    return contacts


if __name__ == "__main__":
    results = prob6("fake_contacts.txt")
    for i, (name, info) in enumerate(results.items()):
        print(name, info)
        if i == 4:  # after printing 5 entries (0 through 4), stop
            break
    
