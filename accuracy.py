import json

def compute_accuracy(model_name:str, dataset_name:str):

    file_path = "outputs/" + model_name + "_" + dataset_name + "_answers.json"
    file = open(file_path, 'r')
    file_string = file.read()
    examples_list = json.loads(file_string)
    file.close()

    total_examples = 0
    correct_examples = 0

    for example in examples_list:

        total_examples += 1

        gold_answer = example["gold_answer"].strip()
        model_answer = example["model_response"].strip()

        if model_answer == gold_answer:
            correct_examples += 1

    
    acc = correct_examples / total_examples
    acc = round(acc, 2)

    return acc






if __name__ == "__main__":
    model_name = "Qwen2.5-7B_instruct"
    dataset = "gsm8k"

    acc = compute_accuracy(model_name, dataset)
    print("Accuracy:", acc)