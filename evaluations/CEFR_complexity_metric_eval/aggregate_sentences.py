import json
import os
import random
import fire



def combine_and_filter_files(data_dir:str, outfile_path:str):

    filtered_examples = []
    CEFR_scores = []

    for root, dirs, files in os.walk(data_dir):

        for file_path in files:

            file = open(os.path.join(data_dir, file_path), 'r')
            file_lines = file.readlines()
            file.close()

            for line in file_lines:
                
                line_list = line.strip().split("\t")
                sentence = line_list[0]
                score_1 = int(line_list[1])
                score_2 = int(line_list[2])
        

                if score_1 == score_2: #only choose sentences where both anotators gave the same score

                    CEFR_scores.append(score_1)

                    filtered_examples.append({
                        "sentence" : sentence,
                        "CEFR_score" : score_1
                    })

    CEFR_scores = list(set(CEFR_scores))
    output_dict = {cs : [] for cs in CEFR_scores}
    
    for ex in filtered_examples: #organize the filtered examples by CEFR score to aid with complexity scoring

        CEFR_score = ex["CEFR_score"]
        output_dict[CEFR_score].append(ex)

    for key in output_dict.keys(): #shuffle the examples in each dict
        random.shuffle(output_dict[key])

    outfile = open(outfile_path, 'w')
    outfile_string = json.dumps(output_dict, indent=2, ensure_ascii=False)
    outfile.write(outfile_string)
    outfile.close()


if __name__ == "__main__":
    fire.Fire(combine_and_filter_files)