import csv,json, fire


def get_table_vals(results_type:str, model_name:str, coef_csv_path:str, lr_stats_path:str):

    '''
    results_type: either main paper or appendix results,
    model_name: the name of the model you want results for
    coef_csv_path: file containing the keyphrase "coefficient_data" with the results for the models/datasets you want (need to manually specify this)
    lr_stats_path: file containing the keyphrase "lr_statistics_data" with the results for the models/datasets you want (need to manually specify this)
    
    '''

    assert results_type in ["main_paper", "appendix"]

    coef_dict = {}

    with open(coef_csv_path, newline='') as csvfile:

        filereader = csv.reader(csvfile)

        for row in filereader:

            if row[0] == model_name:

                dataset = row[1]

                metric = row[2].split("_")[1]
                coef = float(row[3])
                value = row[4].strip().lower()
                if value not in {"true", "false"}:
                    raise ValueError(f"Invalid significance flag {row[4]!r}")
                significant = value == "true"
                print(significant)

                if coef < 0.0 and significant:
                    row_string = "& \\underline{\\textbf{" + str(round(coef, 4)) + "}}, ???\n"

                elif coef > 0.0 and significant:
                    row_string = "& \\textbf{" +  str(round(coef, 4)) + "}, ???\n"

                elif coef < 0.0 and not significant:
                    row_string = "& \\underline{" + str(round(coef, 4)) + "}, ???\n"

                elif coef > 0.0 and not significant:
                    row_string = f"& {str(round(coef, 4))}, ???\n"

                else:
                    raise ValueError()

                coef_dict[f"{dataset}_{metric}"] = row_string

    
    if results_type == "main_paper":

        order = ["SuperGPQA_Core", "SuperGPQA_Full", "MMLU_Core", "MMLU_Full", "Quoref_Core", "Quoref_Full", "CoLA_Core", "CoLA_Full"]

    elif results_type == "appendix":

        order = ["DROP_Core", "DROP_Full", "ScienceQA_Core", "ScienceQA_Full", "GSM8K_Core", "GSM8K_Full"]

    else:
        raise ValueError()

    final_str = ""

    with open(lr_stats_path, newline='') as csvfile:

        filereader = csv.reader(csvfile)

        rows = []

        for row in filereader:
            rows.append(row)

        names = rows[0]

        for combo in order:

            row_string = coef_dict[combo]
            idx = names.index(combo)

            for r in rows:
                
                if r[0] == model_name:

                    if "\\textbf{" in row_string:

                        l_val = "\\textbf{" + str(round(float(r[idx]), 2)) + "}"

                    else:
                        l_val = str(round(float(r[idx]), 2))

                    break

            row_string = row_string.replace("???", l_val)

            # final_str += combo + " " + row_string 
            final_str += row_string 

        
    print("Model:", model_name, "\n")
    print(final_str + "\\\\")


if __name__ == "__main__":
    fire.Fire(get_table_vals)


coef_csv_path = "legacy/outputs/appendix_coefficient_data_main.csv"
lr_stats_path = "legacy/outputs/appendix_lr_statistics_data_main.csv"
