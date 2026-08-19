# sql1.py
"""Volume 1: SQL 1 (Introduction).
Will Martin
Section 2
12/8/2024
"""

import csv
import numpy as np
import sqlite3 as sql
from matplotlib import pyplot as plt

# Problems 1, 2, and 4
def student_db(db_file="students.db", student_info="student_info.csv",
                                      student_grades="student_grades.csv"):
    """Connect to the database db_file (or create it if it doesn’t exist).
    Drop the tables MajorInfo, CourseInfo, StudentInfo, and StudentGrades from
    the database (if they exist). Recreate the following (empty) tables in the
    database with the specified columns.

        - MajorInfo: MajorID (integers) and MajorName (strings).
        - CourseInfo: CourseID (integers) and CourseName (strings).
        - StudentInfo: StudentID (integers), StudentName (strings), and
            MajorID (integers).
        - StudentGrades: StudentID (integers), CourseID (integers), and
            Grade (strings).

    Next, populate the new tables with the following data and the data in
    the specified 'student_info' 'student_grades' files.

                MajorInfo                         CourseInfo
            MajorID | MajorName               CourseID | CourseName
            -------------------               ---------------------
                1   | Math                        1    | Calculus
                2   | Science                     2    | English
                3   | Writing                     3    | Pottery
                4   | Art                         4    | History

    Finally, in the StudentInfo table, replace values of −1 in the MajorID
    column with NULL values.

    Parameters:
        db_file (str): The name of the database file.
        student_info (str): The name of a csv file containing data for the
            StudentInfo table.
        student_grades (str): The name of a csv file containing data for the
            StudentGrades table.
    """
    conn = sql.connect(db_file) #establish connection
    cursor = conn.cursor() #establish cursor
    #drop the following tables if they exist
    cursor.execute("DROP TABLE IF EXISTS MajorInfo;")
    cursor.execute("DROP TABLE IF EXISTS CourseInfo;")
    cursor.execute("DROP TABLE IF EXISTS StudentInfo;")
    cursor.execute("DROP TABLE IF EXISTS StudentGrades;")
    #create the necessary tables:
    cursor.execute("""CREATE TABLE MajorInfo (MajorID INTEGER,MajorName TEXT);""")
    cursor.execute("""CREATE TABLE CourseInfo (CourseId INTEGER,CourseName TEXT);""")
    cursor.execute("""CREATE TABLE StudentGrades (StudentID INTEGER,CourseID INTEGER,Grade TEXT);""")
    cursor.execute("""CREATE TABLE StudentInfo (StudentID INTEGER, StudentName TEXT, MajorID INTEGER);""")
    
    #populate the tables
    major_info_data = [(1, "Math"), (2, "Science"), (3, "Writing"), (4, "Art")]
    course_info_data = [(1, "Calculus"), (2, "English"), (3, "Pottery"), (4, "History")]
    
    cursor.executemany("INSERT INTO MajorInfo (MajorID, MajorName) VALUES (?, ?);", major_info_data)
    cursor.executemany("InSERT INTO CourseInfo(CourseID, CourseName) VALUES (?, ?);", course_info_data)

    #Populate the StudentInfo withe the data from the csv file
    with open(student_info, 'r') as infile:
        reader = csv.reader(infile)
        next(reader, None) #skips the header row
        student_info_data = []
        for row in reader:
            major_id = int(row[2]) if row[2] != '-1' else None
            student_info_data.append((int(row[0]), row[1], major_id))
        cursor.executemany("INSERT INTO StudentInfo (StudentID, StudentName, MajorID) VALUES (?, ?, ?);", student_info_data)
    with open(student_grades, 'r') as infile:
        reader = csv.reader(infile)
        next(reader,)
        student_grades_data = [(int(row[0]), int(row[1]), row[2]) for row in reader]
        cursor.executemany("INSERT INTO StudentGrades (StudentID, CourseID, Grade) VALUES (?, ?, ?);", student_grades_data)
        
    conn.commit() #commit the changes   
    conn.close() #close the connection to the database




# Problems 3 and 4
def earthquakes_db(db_file="earthquakes.db", data_file="us_earthquakes.csv"):
    """Connect to the database db_file (or create it if it doesn’t exist).
    Drop the USEarthquakes table if it already exists, then create a new
    USEarthquakes table with schema
    (Year, Month, Day, Hour, Minute, Second, Latitude, Longitude, Magnitude).
    Populate the table with the data from 'data_file'.

    For the Minute, Hour, Second, and Day columns in the USEarthquakes table,
    change all zero values to NULL. These are values where the data originally
    was not provided.

    Parameters:
        db_file (str): The name of the database file.
        data_file (str): The name of a csv file containing data for the
            USEarthquakes table.
    """
    conn = sql.connect(db_file) #establish connection
    cursor = conn.cursor() #establish cursor
    
    #drop table if it exists
    cursor.execute("DROP TABLE IF EXISTS USEarthquakes")

    #create the table
    cursor.execute('''CREATE TABLE USEarthquakes (Year INTEGER, Month INTEGER, Day INTEGER,
                   Hour INTEGER, Minute INTEGER, Second INTEGER, Latitude REAL, Longitude REAL, Magnitude, Real)''')
    #read in the csv and populate the new table
    with open(data_file, 'r') as infile:
        reader = csv.reader(infile)
        earthquakes_data = []
        for row in reader: 
            if float(row[8]) == 0: #check if 0, skip if so
                continue
            earthquakes_data.append([int(row[0]), #append all of the data to the list
                                     int(row[1]),
                                     int(row[2]) if int(row[2]) != 0 else None, #for the next 4 rows, set to null if it is 0
                                     int(row[3]) if int(row[3]) != 0 else None,
                                     int(row[4]) if int(row[4]) != 0 else None,
                                     int(row[5]) if int(row[5]) != 0 else None,
                                     float(row[6]),
                                     float(row[7]),
                                     float(row[8])])
        cursor.executemany('''INSERT INTO USEarthquakes (Year, Month, Day, Hour, Minute, Second, Latitude, Longitude, Magnitude) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''', earthquakes_data)

    conn.commit() #commit the changes
    conn.close() #close the connection

# Problem 5
def prob5(db_file="students.db"):
    """Query the database for all tuples of the form (StudentName, CourseName)
    where that student has an 'A' or 'A+'' grade in that course. Return the
    list of tuples.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): the complete result set for the query.
    """
    conn = sql.connect(db_file) #establish connection
    cursor = conn.cursor() #establish the cursor
    #Find the students that have either an A or A+
    cursor.execute("""SELECT StudentInfo.StudentName, CourseInfo.CourseName
                   FROM StudentGrades
                   INNER JOIN StudentInfo ON StudentGrades.StudentID = StudentInfo.StudentID
                   INNER JOIN CourseInfo ON StudentGrades.CourseID = CourseInfo.CourseID
                   WHERE StudentGrades.Grade IN ('A', 'A+');""")
    #save the results here
    results = cursor.fetchall()
    conn.close()
    return results
# Problem 6
def prob6(db_file="earthquakes.db"):
    """Create a single figure with two subplots: a histogram of the magnitudes
    of the earthquakes from 1800-1900, and a histogram of the magnitudes of the
    earthquakes from 1900-2000. Also calculate and return the average magnitude
    of all of the earthquakes in the database.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (float): The average magnitude of all earthquakes in the database.
    """
    conn = sql.connect(db_file) #establish connection
    cursor = conn.cursor() #establish the cursor
    #find the magnitudes from 1800-1899
    cursor.execute('''SELECT Magnitude FROM USEarthquakes WHERE Year BETWEEN 1800 and 1899;''')
    m_18_19 = np.ravel(cursor.fetchall())
    #find the magnitudes from 1900-1999
    cursor.execute('''SELECT Magnitude FROM USEarthquakes WHERE Year BETWEEN 1900 and 1999;''')
    m_19_20 = np.ravel(cursor.fetchall())
    #find the average magnitude
    cursor.execute('''SELECT AVG(Magnitude) FROM USEarthquakes;''')
    average = cursor.fetchone()[0]
    #close the connection
    conn.close()
    #establish the figure and title
    plt.figure(figsize=(12,6))
    plt.suptitle("Earthquakes in the US (18th amd 19th century)")
    #first subplot: 18th century
    plt.subplot(121)
    plt.hist(m_18_19, bins = 15, color='red')
    plt.title('18th century earthquakes')
    plt.xlabel('Magnitude')
    plt.ylabel('Frequency')
    #second subplot: 19th century
    plt.subplot(122)
    plt.hist(m_19_20, bins = 15, color='blue')
    plt.title('19th century earthquakes')
    plt.xlabel('Magnitude')
    plt.ylabel('Frequency')
    plt.tight_layout
    plt.show() #display the plots
    
    return average



if __name__ == "__main__":
    #earthquakes_db()
    #prob5()
    #magnitude = prob6("earthquakes.db")
    #print(f"average magnitude = {magnitude}")