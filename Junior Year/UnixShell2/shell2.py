# shell2.py
"""Volume 3: Unix Shell 2.
Will Martin
Section 2
4/8/2025
"""

import os
import subprocess
from glob import glob

# Problem 3
def grep(target_string, file_pattern):
    """Find all files in the current directory or its subdirectories that
    match the file pattern, then determine which ones contain the target
    string.

    Parameters:
        target_string (str): A string to search for in the files whose names
            match the file_pattern.
        file_pattern (str): Specifies which files to search.

    Returns:
        matched_files (list): list of the filenames that matched the file
               pattern AND the target string.
    """
    # initialize a list
    matched = []
    # create a pattern for any directory
    pattern = os.path.join("**", file_pattern)
    # use glob to search through directories and find matches
    for file_path in glob(pattern, recursive=True):
        # open the file
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            # check if it is a match
            if target_string in content:
                # convert the path using os
                rel_path = os.path.relpath(file_path, os.getcwd())
                # append the path to our matches list
                matched.append(rel_path)
        except Exception:
            # Skip files that cannot be opened or read.
            continue
    return matched



# Problem 4
def largest_files(n):
    """Return a list of the n largest files in the current directory or its
    subdirectories (from largest to smallest).
    """
    # use glob to recursively find items
    all_items = glob("**/*", recursive=True)
    # only pull the files
    files = [f for f in all_items if os.path.isfile(f)]
    # initialize a list
    files_sizes = []
    # iterate through the files
    for file in files:
        try:
            # use subprocess to run "ls -l <file>"
            ls_output = subprocess.check_output(["ls", "-l", file]).decode().strip()
            # split on whitespace
            parts = ls_output.split()
            # size is index 4
            size = int(parts[4])
            # append to the list of files and their sizes
            files_sizes.append((file, size))
        except Exception:
            # Skip files that don't read
            continue
    # sort files
    sorted_files = sorted(files_sizes, key=lambda x: x[1], reverse=True)
    # take n largest files.
    top_n = sorted_files[:n]
    # if no files, return empty list
    if not top_n:
        return []
    # smallest file
    smallest_file = top_n[-1][0]
    try:
        # Use subprocess to get line count
        wc_output = subprocess.check_output(["wc", "-l", smallest_file]).decode().strip()
        line_count = wc_output.split()[0]
    except Exception:
        line_count = "0"
    # add line count to "smallest.txt"
    with open("smallest.txt", "w", encoding="utf-8") as out_file:
        out_file.write(line_count)
    # convert file paths to be relative without ./
    rel_paths = []
    for file, _ in top_n:
        rel_path = os.path.relpath(file, os.getcwd())
        if rel_path.startswith("./"):
            rel_path = rel_path[2:]
        rel_paths.append(rel_path)
    return rel_paths

if __name__ == "__main__":
    results = largest_files(5)
    print(results)