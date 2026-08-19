"""Volume 1: SQL 2.
Will Martin
Section 2
1/19/2025
"""

import sqlite3 as sql
import numpy as np


# Problem 1
def prob1(db_file="students.db"):
    """Query the database for the list of the names of students who have a
    'B' grade in any course. Return the list.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): a list of strings, each of which is a student name.
    """
    try:
        with sql.connect(db_file) as conn: #establish the connection
            curs = conn.cursor()           #create the cursor
            names = curs.execute("SELECT SI.StudentName "       #match the student IDs of the two coluns
                                 "FROM StudentInfo AS SI INNER JOIN StudentGrades AS SG " #use an inner search
                                 "ON SI.StudentID == SG.StudentID " 
                                 "Where SG.Grade == 'B';").fetchall() #find the students with Bs
    finally:
        conn.close()
    return list(np.ravel(names))


# Problem 2
def prob2(db_file="students.db"):
    """Query the database for all tuples of the form (Name, MajorName, Grade)
    where 'Name' is a student's name and 'Grade' is their grade in Calculus.
    Only include results for students that are actually taking Calculus, but
    be careful not to exclude students who haven't declared a major.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): the complete result set for the query.
    """
    try:
        with sql.connect(db_file) as conn: #establish the connection
            curs = conn.cursor()
            all_tuples = curs.execute("SELECT SI.StudentName, MI.MajorName, SG.Grade "
                                      "FROM StudentInfo AS SI LEFT OUTER JOIN MajorInfo AS MI " #use an outer join on MajorID
                                      "ON SI.MajorID "
                                      "INNER JOIN CourseInfo as CI, StudentGrades AS SG " # run inner joins on course info as well as student grades
                                      "ON SI.StudentID == SG.StudentID AND SG.CourseID == CI.CourseID "
                                      "WHERE CI.CourseName == 'Calculus';").fetchall() #return all the students taking calculus
    finally:
        conn.close()
    return all_tuples

# Problem 3
def prob3(db_file="students.db"):
    """Query the given database for tuples of the form (MajorName, N) where N
    is the number of students in the specified major. Sort the results in
    descending order by the counts N, then in alphabetic order by MajorName.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): the complete result set for the query.
    """
    try:
        with sql.connect(db_file) as conn:
            curs = conn.cursor() #establish the connection

            result = curs.execute("SELECT MI.MajorName, COUNT(*) AS num_students " #count the number of students
                                  "FROM StudentInfo AS SI LEFT OUTER JOIN MajorInfo AS MI " #outer join on the student and major info based on major ID
                                  "ON MI.MajorID == SI.MajorID " 
                                  "GROUP BY MI.MajorName " #Group by the major name
                                  "ORDER BY num_students DESC, MI.MajorName ASC;").fetchall()   #order descending       

    finally:
        conn.close()
    
    return result


# Problem 4
def prob4(db_file="students.db"):
    """Query the database for tuples of the form (StudentName, N, GPA) where N
    is the number of courses that the specified student is in and 'GPA' is the
    grade point average of the specified student according to the following
    point system.

        A+, A  = 4.0    B  = 3.0    C  = 2.0    D  = 1.0
            A- = 3.7    B- = 2.7    C- = 1.7    D- = 0.7
            B+ = 3.4    C+ = 2.4    D+ = 1.4

    Order the results from greatest GPA to least.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): the complete result set for the query.
    """
    try:
        with sql.connect(db_file) as conn:
            curs = conn.cursor() #establish the connection

            majors = curs.execute("SELECT SI.StudentName, COUNT(*), AVG(CASE SG.Grade " #go throughh and calculate the average grade
                                        "WHEN 'A+' THEN 4.0 " #establish the grade scale:
                                        "WHEN 'A' THEN 4.0 " 
                                        "WHEN 'A-' THEN 3.7 "
                                        "WHEN 'B+' THEN 3.4 "
                                        "WHEN 'B' THEN 3.0 "
                                        "WHEN 'B-' THEN 2.7 "
                                        "WHEN 'C+' THEN 2.4 "
                                        "WHEN 'C' THEN 2.0 "
                                        "WHEN 'C-' THEN 1.7 "
                                        "WHEN 'D+' THEN 1.4 "
                                        "WHEN 'D' THEN 1.0 "
                                        "WHEN 'D-' THEN 0.7 "
                                        "ELSE 0 END) AS gpa "
                                    "FROM StudentGrades AS SG "
                                "INNER JOIN StudentInfo AS SI " #complete an inner join on student info
                                "ON SG.StudentID == SI.StudentID "
                                "GROUP BY SG.StudentID " #group by grades on ID then order by descending GPA
                                "ORDER BY gpa DESC;").fetchall() 

    finally:
        conn.close()

    return majors



# Problem 5
def prob5(db_file="mystery_database.db"):
    """Use what you've learned about SQL to identify the outlier in the mystery
    database.

    Parameters:
        db_file (str): the name of the database to connect to.

    Returns:
        (list): outlier's name, outlier's ID number, outlier's eye color, outlier's height
    """
    try:
        with sql.connect(db_file) as conn:
            curs = conn.cursor() #establish the connection
            curs.execute("PRAGMA case_sensitive_like = TRUE;") #search table 2 for any descriptions that may be outliers in the database
            # curs.execute("""
            #     SELECT ID_number, description
            #     FROM Table_2
            #     WHERE description NOT LIKE '5galaxy far, far away%'
            #     AND (description LIKE '%Earth%'
            #     OR description LIKE '%Starfleet%'
            #     OR description LIKE '%20th century%');
            #              """)
            # outlier = curs.fetchone() #fetch the outlier
            # outlierid, _ = outlier #assign the variable
            # #now, match the data from table 1 to the outlier's ID
            query  = curs.execute("""
                        SELECT
                            t1.name
                            t2.ROWID,
                            t3.eye_color
                            t3.height
                        FROM
                            Table_2 t2
                        LEFT JOIN Table_1 t1 ON t2.ROWID = t1.ROWID
                        LEFT JOIN Table_3 t3 ON t2.ROWID = t3.ROWID
                        WHERE
                            t2.description NOT LIKE '%galaxy far, far away%'
                            AND (t2.description LIKE '%Earth%'
                            OR t2.description LIKE '%Starfleet%'
                            OR t2.description LIKE '%20th century%');
                                """).fetchone()
            # curs.execute("""
            #     SELECT name
            #     FROM Table_1
            #     WHERE ROWID = ?;
            # """, (outlierid,))
            # name = curs.fetchone()
            # result = name[0] if name else "Unknown"
            # #now, match the data from table 2 to the outlier's ID
            # traits = curs.execute("""
            #     SELECT eye_color, height
            #     FROM Table_3
            #     WHERE ROWID = ?;
            # """, (outlierid,)).fetchone()
            # eye_color, height = traits if traits else ("Unknown", "Unknown")
    finally: #close the connection
        curs.close()
    
    #return [result, str(outlierid), eye_color, str(height)] #return the outlier and their info
    return query


if __name__ == "__main__":
    # print(prob1())
    # print(prob2())
    # print(prob3())
    # print(prob4())
    print(prob5())