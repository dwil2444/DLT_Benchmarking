import csv
import fire
import json
import os
from collections import defaultdict

def get_model_and_dataset_map():

    return {
        "meta-llama": "LLaMA-3-8B",
        "mistralai": "Mistral-7B",
        "allenai": "OLMo-3-7B",
        "Qwen": "Qwen-2.5-7B",
        "supergpqa": "SuperGPQA",
        "mmlu": "MMLU",
        "quoref": "Quoref",
        "gsm8k": "GSM8K",
        "sciqa": "ScienceQA",
        "drop": "DROP",
        "cola": "CoLA"
    }


def combine_coef_files(dir_name:str, outfile_path:str):

    file_paths = []
    model_dataset_map = get_model_and_dataset_map()
    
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

            #added this fix because the original files have either "Full" or "Core" as the metric, but this adds LACE in front of them to make it nicer
            rt0 = rows_temp[0]
            metric_idx = rt0.index("Metric")
            rt1 = rows_temp[1]
            rt1[metric_idx] = f"LACE_{rt1[metric_idx]}"

            rt1[0] = model_dataset_map[rt1[0]] #reformat the model name
            rt1[1] = model_dataset_map[rt1[1]] #reformat the dataset name

            if rows == []: #if the list is empty, add the header names first and then the rest of the info
                rows.append(rt0)
            
            rows.append(rt1) #add the info below the header

    with open(outfile_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def combine_lr_stat_files(dir_name:str, outfile_path:str):

    file_paths = []
    model_dataset_map = get_model_and_dataset_map()
    
    for root, dirs, files in os.walk(dir_name):

        for file_path in files:

            file_paths.append(dir_name + "/" + file_path)
    
    datasets= []
    models = []
    file_dicts = []

    for file_path in file_paths:

        with open(file_path, 'r') as f:

            file_dict = json.loads(f.read())
            file_dicts.append(file_dict)

            dataset = model_dataset_map[file_dict["dataset"]]
            lace_metric = file_dict["lace_metric"]

            datasets.append(f"{dataset}_{lace_metric}")
            models.append(file_dict["model"])

    datasets = list(set(datasets)) #remove duplicates
    models = list(set(models)) #remove duplicates

    first_row = ["Model"] + datasets

    model_rows = {}

    for model in models:

        for file_dict in file_dicts:

            if file_dict["model"] != model:
                continue

            if model not in model_rows.keys():
                model_rows[model] = [model_dataset_map[model]] + [None for _ in datasets]

            dataset = model_dataset_map[file_dict["dataset"]]
            lace_metric = file_dict["lace_metric"]
            lr_stat = file_dict["lr_stat"]

            dataset_full_name = f"{dataset}_{lace_metric}"

            idx = first_row.index(dataset_full_name) #get the index of the dataset + LACE metric we're using
            model_rows[model][idx] = lr_stat 
    
    with open(outfile_path, 'w', newline='') as f:

        writer = csv.writer(f)
        writer.writerow(first_row)

        for r in model_rows.values():
            writer.writerow(r)




                

    
    



    



def main(file_type:str, dir_name:str, outfile_path:str):

    if file_type == "coefficient":
        combine_coef_files(dir_name, outfile_path)

    elif file_type == "lr_stat":
        combine_lr_stat_files(dir_name, outfile_path)



if __name__ == "__main__":
    fire.Fire(main)