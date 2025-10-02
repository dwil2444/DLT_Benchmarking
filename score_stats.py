import csv
import numpy as np


def get_csv_stats(csv_1_path:str, csv_2_path:str):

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

    score_1_variance = np.var(scores_1_np)
    score_2_variance = np.var(scores_2_np)
        
    return correlation, score_1_variance, score_2_variance

def get_correlations_all_models(models:list, n_bins:int):

    for model in models:

        acc_csv_path = "outputs/" + model + "_outputs_LC/" + model + "_bin_stats_correct_" + str(n_bins) + "_bins.csv"
        f1_csv_path = "outputs/" + model + "_outputs_LC/" + model + "_bin_stats_f1_score_" + str(n_bins) + "_bins.csv"

        correlation, _, _ = get_csv_stats(acc_csv_path, f1_csv_path)

        print("Correlation for", model, ":", correlation)

def get_variance_all_models(models:list):

    for model in models:

        acc_csv_path = "outputs/" + model + "_outputs/" + model + "_bin_stats_accuracy.csv"
        f1_csv_path = "outputs/" + model + "_outputs/" + model + "_bin_stats_f1.csv"

        _, acc_var, f1_var = get_csv_stats(acc_csv_path, f1_csv_path)

        print(model)
        print("Variance (accuracy):", acc_var)
        print("Variance (f1):", f1_var)
        print("==" * 50)




if __name__ == "__main__":

    models = ["gemma", "meta-llama", "mistralai", "Qwen"]
    n_bins = 6

    get_correlations_all_models(models, n_bins)

    #get_variance_all_models(models)