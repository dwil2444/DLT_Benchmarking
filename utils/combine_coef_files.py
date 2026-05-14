import csv
import fire
import os

def combine_files(dir_name:str, outfile_path:str):

    file_paths = []
    
    for root, dirs, files in os.walk(dir_name):

        for file_path in files:

            if "coefficient_data.csv" in file_path:
                file_paths.append(file_path)

    rows = []
    
    for file_path in file_paths:

        file_path = dir_name + "/" + file_path

        with open(file_path, 'r', newline='') as f:

            reader = csv.reader(f)
            rows_temp = []

            for row in reader:
                rows_temp.append(row)

            if rows == []: #if the list is empty, add the header names first and then the rest of the info
                rows += rows_temp
            
            else:
                rows.append(rows_temp[1]) #get only the info row

    with open(outfile_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)



if __name__ == "__main__":
    fire.Fire(combine_files)