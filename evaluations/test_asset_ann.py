import fire
import pandas as pd
from tqdm import tqdm
import os
import seaborn as sns
import matplotlib.pyplot as plt
from multiprocessing import Pool

from data.loader import load_hf_dataset
from dlt.complexity import compute_dlt_complexity_normalized
from complexity_metrics.tunit_length import compute_mean_tunit_length
from complexity_metrics.dependency_length import compute_mean_dependency_length
from complexity_metrics.num_sub_clauses import count_subordinate_clauses
from utils.logger import CustomLogger


def load_asset_ann():

    sents_dict = {}
    examples = []

    original_sents_df = []
    simplified_sents = []
    sentence_ids = []

    with open("evaluations/asset_ann/asset.test.orig.txt", 'r') as f_orig:
        original_sents = f_orig.readlines()

    
    for line in original_sents:

        line_list = line.split("\t")
        id = int(line_list[0])
        original_sentence = line_list[1].strip()

        sents_dict[id] = {"source": original_sentence, "references": []}

    refs_dir = "evaluations/asset_ann/refs"

    for root, dirs, files  in os.walk(refs_dir):

        for file_path in files:

            file = open(refs_dir + "/" + file_path, 'r')

            for line in file.readlines(): #get a list of simplified references for each original sentence

                if line.strip(): #should have some text to parse
                    line_list = line.split("\t")
                    sentence_id = int(line_list[0])
                    simplified_sentence = line_list[1].strip()

                    sents_dict[sentence_id]["references"].append(simplified_sentence)


    for id in sents_dict.keys():

        examples.append(sents_dict[id]) #get examples with all references added


    return examples
        

    




if __name__ == "__main__":
    load_asset_ann()