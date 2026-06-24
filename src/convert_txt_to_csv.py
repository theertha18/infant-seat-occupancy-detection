## Program to convert txt files into csv files with a specified delimiter
# Program will run as the following
# 1. ) List all files from input directory
# 2. ) Convert txt file to csv file and give output with the same filename

# importing pandas library
from os import listdir
from os.path import isdir, isfile, join
from posixpath import basename  # Not used in the current script
import pandas as pd

## List all files from directory
while (True):
    path = input("Type in the path here: ")  # Prompt user for directory path
    if (isdir(path) == False):  # Check if the given path is a valid directory
        print("The input directory is not exist!.")  # Notify user if invalid
        continue  # Ask again
    else:
        listTxtFiles = listdir(path)  # List all files in the directory
        break  # Exit loop if valid path is given

# Loop through each file in the directory
for filename in listTxtFiles:
    filenameWithPath = path + "\\" + filename  # Construct full file path

    file = pd.read_csv(filenameWithPath, delimiter='\t')  # Read as tab-delimited text file

    filenameWithPath = filenameWithPath.replace('.txt', '.csv')  # Replace .txt extension with .csv

    # Store dataframe into csv file (no index column saved)
    file.to_csv(filenameWithPath, index=None)

print("End of program")  # Notify user that conversion is complete
