import json


def eval_dlt(infile_path:str):

    with open(infile_path, 'r') as infile:
        infile_str = infile.read()
        infile_dict = json.loads(infile_str)

    







if __name__ == "__main__":
    pass