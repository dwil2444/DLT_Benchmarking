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

coef_csv_path = "outputs/appendix_coefficient_data.csv"
lr_stats_path = "outputs/appendix_lr_statistics_data.csv"

coef_dict = {}

#index 0: Model
#index 1: Dataset
#index 2: Metric
#index 3: Coefficient
#index 4: Significant

#Table order: SuperGPQA (core, ful), MMLU (core, ful), Quoref (core, ful), CoLA (core, ful)

model_name = "Qwen-2.5-7B"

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

print(coef_dict)

order = ["SuperGPQA_Core", "SuperGPQA_Full", "MMLU_Core", "MMLU_Full", "Quoref_Core", "Quoref_Full", "CoLA_Core", "CoLA_Full"]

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













            



            

    
            





        
