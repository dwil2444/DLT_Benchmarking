from wordfreq import word_frequency
import pronouncing
from nltk.tokenize import RegexpTokenizer
import math

def get_word_freq(word:str):
    #Approxmiate the word's frequency in English
    return word_frequency(word, "en", wordlist='best', minimum=0.0)

def get_word_length(word:str):
    #Get the word's length (number of letters)
    return len(word)

def syllable_count(word):
    #From https://stackoverflow.com/questions/46759492/syllable-count-in-python, use heuristics to calculate the number of syllables in a word based on its letters
    word = word.lower()
    count = 0
    vowels = "aeiouy"
    if word[0] in vowels:
        count += 1
    for index in range(1, len(word)):
        if word[index] in vowels and word[index - 1] not in vowels:
            count += 1
    if word.endswith("e"):
        count -= 1
    if count == 0:
        count += 1
    return count

def get_num_syllables(word:str):
    #Calculate the number of syllables in a word. First try using pronunciation library, but use heuristic function if that fails

    try:
        #https://pronouncing.readthedocs.io/en/latest/tutorial.html#counting-syllables
        pronunciation_list = pronouncing.phones_for_word(word)
        num_syllables = pronouncing.syllable_count(pronunciation_list[0])

    except IndexError: #empty pronunciation list means the word couldn't be mapped to a syllable count
        num_syllables = syllable_count(word) #might not be 100% accurate but it is at least an approximation if the previous method can't identify the word

    return num_syllables

def get_sentence_words(sentence:str):
    #From https://www.geeksforgeeks.org/nlp/how-to-remove-punctuations-in-nltk/
    tokenizer = RegexpTokenizer(r'\w+') 
    tokens = tokenizer.tokenize(sentence)

    return tokens

def compute_lexical_complexity(sentence:str, freq_weight:float=1.0, len_weight:float=1.0, syllable_weight:float=1.0):
    
    words = get_sentence_words(sentence)

    complexities = []

    for i in range(len(words)):

        word = words[i]

        word_freq = get_word_freq(word) #lower = more complex 
        
        try:
            word_freq_adjusted = -math.log(word_freq) * freq_weight #higher = less frequent, more complex
        
        except ValueError: #assign a small frequency/higher negative log value to this value 
            word_freq_adjusted = 10 * freq_weight #TODO how big should I make this? POS tage for proper names? Context?

        word_len = get_word_length(word) * len_weight #higher = more_complex

        num_syllables = get_num_syllables(word) * syllable_weight #higher = more complex

        word_level_complexity = word_freq_adjusted + word_len + num_syllables

        complexities.append(word_level_complexity)

    avg_complexity = sum(complexities) / len(complexities)
    max_complexity = max(complexities)

    output_dict = {"avg_complexity": avg_complexity, "max_complexity": max_complexity}

    return output_dict

        

if __name__ == "__main__":

    sentence = "I had a grapefruit, a banana, and some cereal for breakfast. Yay!"
    complexity_dict = compute_lexical_complexity(sentence, syllable_weight=3.0)

    print("Avg complexity:", complexity_dict["avg_complexity"])
    print("Max complexity:", complexity_dict["max_complexity"])




