import os
import pandas as pd
from tqdm import tqdm
tqdm.pandas()
import nltk
from nltk.tag.stanford import StanfordNERTagger
st = StanfordNERTagger("/projectnb/vkolagrp/sbit/neurovlm/utils/stanford-ner-2020-11-17/classifiers/english.all.3class.distsim.crf.ser.gz",
                       "/projectnb/vkolagrp/sbit/neurovlm/utils/stanford-ner-2020-11-17/stanford-ner.jar")
os.chdir("/projectnb/vkolagrp/sbit/neurovlm/")

def create_text(row: pd.Series, columns: list) -> str:
    """Creates a concatenated text from the specified columns in a DataFrame row.

    Args:
        row (pd.Series): _row of the DataFrame.
        columns (list, optional): columns to concatenate.

    Returns:
        str: concatenated text.
    """
    context = ""
    for col in columns:
        if pd.notna(row[col]):
            context += f"{col}:\n {row[col]}\n\n"
    return context.strip()

def remove_sentences_with_person(text):
    # Split into sentences
    sentences = nltk.sent_tokenize(text)
    filtered_sentences = []
    
    flag = len(sentences)
    for i, sentence in enumerate(sentences):
        # Get tokens and their NER tags
        tokens = nltk.word_tokenize(sentence)
        # Use Stanford NER Tagger to get tags
        tags = st.tag(tokens)
        
        # Check if sentence contains any PERSON tag
        if not any(tag[1] == 'PERSON' for tag in tags):
            filtered_sentences.append(sentence)
    
    # Reconstruct text preserving original formatting
    filtered_text = ' '.join(filtered_sentences)
    return filtered_text

def main():
    # Load the data
    bmc_datapath = "data/BMC_processed.csv"
    bmc_data = pd.read_csv(bmc_datapath)

    # Clean the IMPRESSION column of PII
    bmc_data['CLEAN IMPRESSION'] = bmc_data['IMPRESSION'].progress_apply(remove_sentences_with_person)

    # Save the cleaned data
    bmc_data.to_csv(bmc_datapath, index=False)
    print("PII cleaning completed and saved to", bmc_datapath)

if __name__ == "__main__":
    main()
