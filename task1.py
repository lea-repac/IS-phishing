"""
Prepare data for work
1. load data
2. exploration
3. cleaning
4. anonymisation
5. splits
"""

# import libraries
import numpy as np
import pandas as pd
import nltk
import string

from datasets import load_dataset

# loading datasets
dataset = load_dataset('zefang-liu/phishing-email-dataset')
# should print out DatasetDict with only one split - train
print(dataset)

# convert dataset to pandas
data = dataset['train'].to_pandas()

"""
DATA (unprocessed):
-> labels: Email Type, Email Text
-> splits: Train
"""

# test if converting is ok
print(data.shape) # (18650, 3)
print(data["Email Type"].value_counts()) # Safe Email-11322, Phishing Email-7328

# tu naredimo še preštevanje classov itd, to je v analizi, tu ni treba

"""
Removes missing and duplicated texst
-> always keeps the first appearance of the text if both have the same Email Type
-> if duplicates have different labels (ex. one is Safe, one is Phising) remove both
    (we cannot know for sure which one is the correct one)
"""
def prepare_data(d):
    data = d.copy()

    # 1. remove missing and duplicated texts
    # count missing texts
    data["Email Text"] = data["Email Text"].str.strip()
    missing = data["Email Text"].isna() | (data["Email Text"] == "")
    print("Missing: ", missing.sum())

    # remove missing texts
    data_t = data[~missing]

    # count duplicated texts with the same Email Type (keep first appearance)
    dup = data_t.duplicated(subset=("Email Text", "Email Type"))
    duplicates = dup.sum()
    # remove these duplicates
    data_u = data_t[~dup]

    # count duplicated texts with different Email Type (discard all)
    dup = data_u.duplicated(subset="Email Text", keep=False)
    duplicates += dup.sum()
    # remove these duplicated
    data_final = data_u[~dup]

    print("Duplicated: ", duplicates)

    return data_final



