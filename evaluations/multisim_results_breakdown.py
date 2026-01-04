import csv
from collections import defaultdict
import pandas as pd
import fire
from tqdm import tqdm
from evaluations.benchmark_syntactic_metrics import plot_positive_deltas, plot_correlations


def get_scores_by_language(csv_path:str):

    lang_dict = {}
    items_list = []
    
    with open(csv_path, newline='') as csvfile:

        reader = csv.reader(csvfile)

        for row in reader:
            items_list.append(row)


    #Indices: [
    #          'source', 0
    #          'lang', 1
    #          'dlt_core', 2
    #          'dlt_full', 3
    #          'tunit_len', 4
    #          'mdl', 5
    #          'sub_clause', 6
    #          'length', 7
    #          'Δ dlt_core', 8
    #          'Δ dlt_full', 9
    #          'Δ tunit_len', 10
    #          'Δ mdl', 11
    #          'Δ sub_clause', 12
    #          'Δ length' 13
    #         ]


    for row in tqdm(items_list[1:]):
        
        lang = row[1]
        dlt_core_delta = float(row[8])
        dlt_full_delta = float(row[9])
        tunit_len_delta = float(row[10])
        mdl_delta = float(row[11])
        sub_clause_delta = float(row[12])
        length_delta = float(row[13])

        if lang not in lang_dict.keys():
            lang_dict[lang] = defaultdict(list)
        
        lang_dict[lang]["Δ dlt_core"].append(dlt_core_delta)
        lang_dict[lang]["Δ dlt_full"].append(dlt_full_delta)
        lang_dict[lang]["Δ tunit_len"].append(tunit_len_delta)
        lang_dict[lang]["Δ mdl"].append(mdl_delta)
        lang_dict[lang]["Δ sub_clause"].append(sub_clause_delta)
        lang_dict[lang]["Δ length"].append(length_delta)


    lang_map = {"de" : "German", "fr" : "French", "it" : "Italian"}


    for lang in lang_dict.keys():

        df_old = pd.DataFrame(lang_dict[lang])
        df = df_old.rename(columns={"dlt_core" : "LACE_core", 
                                "dlt_full" : "LACE_full",
                                "Δ dlt_core" : "Δ LACE_core",
                                "Δ dlt_full" : "Δ LACE_full"})

        plot_positive_deltas(df, "outputs/multisim_" + lang + "_positive_deltas_results_breakdown.pdf", "MultiSim - " + lang_map[lang])
        plot_correlations(df, "outputs/multisim_" + lang + "_correlations_results_breakdown.pdf", "MultiSim - " + lang_map[lang])
        


if __name__ == "__main__":
    fire.Fire(get_scores_by_language)