import json
from dlt.complexity import compute_dlt_complexity_normalized
from nltk.tokenize import RegexpTokenizer
import fire


def get_length(string:str):

    #split words by whitespace

    tokenizer = RegexpTokenizer(r'\w+') #https://www.geeksforgeeks.org/nlp/how-to-remove-punctuations-in-nltk/
    tokens = tokenizer.tokenize(string)

    return len(tokens)

def get_complexity(infile_path:str, outfile_path:str, complexity_metric:str):

    with open(infile_path, 'r') as CEFR_examples_file:
        CEFR_examples_str = CEFR_examples_file.read()
        CEFR_examples_dict = json.loads(CEFR_examples_str)


    for score in CEFR_examples_dict.keys():

        #dlt metric
        dlt_no_discourse_sum = 0.0
        dlt_with_discourse_sum = 0.0

        #length metric
        lengths_sum = 0

        total_num_examples = 0

        examples_list = CEFR_examples_dict[score]

        for example in examples_list:

            sentence = example["sentence"]

            if complexity_metric == "dlt":

                total_num_examples += 1
                    
                dlt_complexity_dict = compute_dlt_complexity_normalized(sentence)
                dlt_complexity_no_discourse = dlt_complexity_dict["total"]
                dlt_complexity_with_discourse = dlt_complexity_dict["total"] + dlt_complexity_dict["discourse"]

                dlt_no_discourse_sum += dlt_complexity_no_discourse
                dlt_with_discourse_sum += dlt_complexity_with_discourse
                
                example["dlt_complexity_no_discourse"] = dlt_complexity_no_discourse
                example["dlt_complexity_with_discourse"] = dlt_complexity_with_discourse

            elif complexity_metric == "length":

                total_num_examples += 1
                sentence_length = get_length(sentence)
                lengths_sum += sentence_length

                example["sentence_length"] = sentence_length

            else:
                raise ValueError("Metric: {} is not accounted for by this code.".format(complexity_metric))
            
        if complexity_metric == "dlt":
            avg_dlt_no_discourse = dlt_no_discourse_sum / total_num_examples
            avg_dlt_with_discourse = dlt_with_discourse_sum / total_num_examples

            CEFR_examples_dict[score] = {
                "examples" : examples_list,
                "avg_dlt_no_discourse" : avg_dlt_no_discourse,
                "avg_dlt_with_discourse" : avg_dlt_with_discourse
            }

            print("Score level", score, "avg dlt complexity (no discourse):", avg_dlt_no_discourse)
            print("Score level", score, "avg dlt complexity (with discourse):", avg_dlt_with_discourse)
            print("==" * 50)

        elif complexity_metric == "length":

            avg_sentence_length = lengths_sum / total_num_examples

            CEFR_examples_dict[score] = {
                "examples" : examples_list,
                "avg_sentence_length" : avg_sentence_length
            }

            print("Score level", score, "average length:", avg_sentence_length)


    outfile = open(outfile_path, 'w')
    outfile_string = json.dumps(CEFR_examples_dict, indent=2, ensure_ascii=False)
    outfile.write(outfile_string)
    outfile.close()


if __name__ == "__main__":
    fire.Fire(get_complexity)