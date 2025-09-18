import csv
import numpy as np


def get_csv_correlations(csv_1_path:str, csv_2_path:str):

    csv_1 = open(csv_1_path, newline='')
    csv1reader = csv.reader(csv_1)

    csv_2 = open(csv_2_path, newline='')
    csv2reader = csv.reader(csv_2)

    scores_1 = []
    scores_2 = []

    is_first_row = True
    for row1 in csv1reader: #don't use first element which is the row title
        
        if is_first_row:
            is_first_row = False
            continue
        
        scores_1.append(float(row1[3]))

    is_first_row = True
    for row2 in csv2reader:
        
        if is_first_row:
            is_first_row = False
            continue
        
        scores_2.append(float(row2[3]))

    scores_1_np = np.array(scores_1) 
    scores_2_np = np.array(scores_2) #don't use first element which is the row title
    
    correlation = np.corrcoef(scores_1_np, scores_2_np)[0][1]
        
    return correlation

def get_correlations_all_models(models:list):

    for model in models:

        acc_csv_path = "outputs/" + model + "_outputs/" + model + "_bin_stats_accuracy.csv"
        f1_csv_path = "outputs/" + model + "_outputs/" + model + "_bin_stats_f1.csv"

        correlation = get_csv_correlations(acc_csv_path, f1_csv_path)

        print("Correlation for", model, ":", correlation)








if __name__ == "__main__":

    models = ["gemma", "meta-llama", "mistralai", "Qwen"]

    get_correlations_all_models(models)