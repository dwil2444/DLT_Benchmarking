#https://huggingface.co/docs/transformers/model_doc/roberta?usage=AutoModel#transformers.RobertaConfig

# import torch
# from transformers import AutoTokenizer, RobertaForMaskedLM
# import numpy as np

# tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
# model = RobertaForMaskedLM.from_pretrained("abhi1nandy2/Europarl-roberta-base")
# inputs = tokenizer("Plants create several things through a process known as photosynthesis", "photosynthesis", "<mask>", return_attention_mask = True, return_token_type_ids=True, return_tensors="pt").to(model.device)

# input_ids = inputs["input_ids"]
# token_type_ids = inputs["token_type_ids"]
# attention_mask = inputs["attention_mask"]

# print(inputs)
# print("==" * 50)
# print(input_ids)
# print("==" * 50)
# print(token_type_ids)
# print("==" * 50)
# print(attention_mask)

# with torch.no_grad():
#     outputs = model(input_ids, attention_mask, token_type_ids)
#     logits = outputs.logits

# print(outputs)

# mask_token_index = (inputs.input_ids == tokenizer.mask_token_id)[0].nonzero(as_tuple=True)[0]
# predicted_token_id = logits[0, mask_token_index].argmax(axis=-1)
# predicted_token = tokenizer.decode(predicted_token_id)

# print(f"The predicted token is: {predicted_token}")

# from collections import defaultdict

# d = defaultdict(list)
# d["example"].append("appended text!")
# print(d)
# print(type(d))
# d = dict(d)
# print(d)
# print(type(d))


# import torch
# print("CUDA:", torch.cuda.is_available())


# import os

# dataset = "mmlu"
# dir_name = f"outputs/{dataset}_lrt_results"


# for root, dirs, files in os.walk(dir_name):

#     for source_file in files:

#         source_file = dir_name + "/" + source_file

#         if "df.csv" in source_file:
#             dest_file = source_file.replace("df.csv", f"{dataset}_df.csv")

#         elif "coefficient_data.csv" in source_file:
#             dest_file = source_file.replace("coefficient_data.csv", f"{dataset}_coefficient_data.csv")

#         os.rename(source_file, dest_file)


# from collections import Counter
# import json

# option_lens = []

# with open("data/sciqa/eval.json") as f:

#     examples_list = json.loads(f.read())

#     for example in examples_list:
#         options = example["options"]
#         num_options = len(options)
#         option_lens.append(num_options)

#     c = Counter(option_lens)
#     print(c)

#     num_examples = len(option_lens)
    
#     for k in c.keys():
#         c[k] = c[k] / num_examples

#     print(c)


import csv
from collections import defaultdict

coef_csv_path = "legacy/outputs/appendix_coefficient_data_main.csv"
lr_stats_path = "legacy/outputs/appendix_lr_statistics_data_main.csv"

coef_dict = {}

#index 0: Model
#index 1: Dataset
#index 2: Metric
#index 3: Coefficient
#index 4: Significant

#Table order: SuperGPQA (core, ful), MMLU (core, ful), Quoref (core, ful), CoLA (core, ful)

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
                significant = eval(row[4]) #https://www.geeksforgeeks.org/python/python-convert-string-truth-values-to-boolean/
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

coef_csv_path = "legacy/outputs/appendix_coefficient_data_main.csv"
lr_stats_path = "legacy/outputs/appendix_lr_statistics_data_main.csv"


# import json, re
# from tqdm import tqdm

# models = ["allenai", "meta-llama", "mistralai", "Qwen"]
# datasets = ["cola", "drop", "gsm8k", "mmlu", "quoref", "sciqa", "supergpqa"]

# dir_1 = "outputs"
# dir_2 = "/p/saliencyoracle/dlt_benchmark"

# dir_2_map = {
#     "allenai": "olmo3_7b",
#     "meta-llama": "llama3.1_8b",
#     "mistralai": "mistral_7b",
#     "Qwen": "qwen2.5_7b"

# }

# gsm8k_map = {
#     "allenai": "olmo",
#     "meta-llama": "meta-llama",
#     "mistralai": "mistralai",
#     "Qwen": "Qwen"

# }

# for model in models:

#     for dataset in tqdm(datasets):

#         with open(f"{dir_1}/{model}_{dataset}_answers.json", 'r') as f1:
#             f1_examples = json.loads(f1.read())

#         if dataset == "drop" or dataset == "quoref":
        
#             with open(f"{dir_2}/{dataset}/outputs/{model}/{dir_2_map[model]}/{model}_instruct_{dataset}_answers.json") as f2:
#                 f2_examples = json.loads(f2.read())

#         elif dataset == "gsm8k":
#             with open(f"{dir_2}/{dataset}/{model}/{dir_2_map[model]}/{gsm8k_map[model]}_instruct_{dataset}_answers.json") as f2:
#                 f2_examples = json.loads(f2.read())

#         elif dataset == "sciqa":
#             with open(f"{dir_2}/new_sciqa/{model}/{dir_2_map[model]}/{model}_instruct_{dataset}_answers.json") as f2:
#                 f2_examples = json.loads(f2.read())

#         else:
#             with open(f"{dir_2}/{dataset}/{model}/{dir_2_map[model]}/{model}_instruct_{dataset}_answers.json") as f2:
#                 f2_examples = json.loads(f2.read())

#         # try:
#         #     assert len(list(f1_examples[0].keys())) == len(list(f2_examples[0].keys()))

#         # except:
#         #     print(f1_examples[0].keys())
#         #     print(f2_examples[0].keys())
#         #     raise ValueError()

#         # try:

#         #     for k1, k2 in zip(sorted(list(f1_examples[0].keys())), sorted(list(f2_examples[0].keys()))):

#         #         if k1 != k2:
#         #             assert (k1 == "gold_answer" and k2 == "gold_answers") or (k2 == "gold_answer" and k1 == "gold_answers")
        
#         # except:
            
#         #     print(k1, k2)

#         # for e1 in f1_examples:

#         #     for e2 in f2_examples:

#         #         if e1["id"] == e2["id"]:

#         #             try:
#         #                 assert e1["question"] == e2["question"]
#         #                 assert e1["model_response"] == e2["model_response"]

#         #             except:
#         #                 print(model, dataset)
#         #                 print(e1)
#         #                 print("==" * 60)
#         #                 print(e2)
#         #                 print("++" * 60)
        


# import json
# from tqdm import tqdm

# models = ["allenai", "meta-llama", "mistralai", "Qwen"]
# datasets = ["cola", "drop", "gsm8k", "mmlu", "quoref", "sciqa", "supergpqa"]

# dir_1 = "legacy/outputs"
# dir_2 = "legacy/similarity_testing"

# for model in models:

#     for dataset in tqdm(datasets):


#         with open(f"{dir_1}/{model}_{dataset}_answers.json", 'r') as f1:
#             f1_examples = json.loads(f1.read())

#         with open(f"{dir_2}/{model}_instruct_{dataset}_answers.json", 'r') as f2:
#             f2_examples = json.loads(f2.read())

#         assert f1_examples == f2_examples

        # try:
        #     assert list(f1_examples[0].keys()) == list(f2_examples[0].keys())
        # except:
        #     print(model, dataset)
        #     print(list(f1_examples[0].keys()), list(f2_examples[0].keys()))


        # for e1 in tqdm(f1_examples):
        #     for e2 in f2_examples:
        #         if e2["id"] == e1["id"]:

        #             try:
        #                 assert e2["question"] == e1["question"]
        #                 assert e2["model_response"] == e1["model_response"]
        #             except:
        #                 print(e1)
        #                 print("==" * 60)
        #                 print(e2)
        #                 print("++" * 60)


        # try:

        #     assert f1_examples == f2_examples
        
        # except:
        #     for e1 in f1_examples:
        #         for e2 in f2_examples:
        #             if e2["id"] == e1["id"]:
        #                 if e1 != e2:
        #                     print(e1)
        #                     print("==" * 60)
        #                     print(e2)
        #                     print("++" * 60)

        


            
                
                
               









            



            

    
            





        
