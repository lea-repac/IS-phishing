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
import re
import stanza


# FUNCTIONS
# ======================================= EXPLORING DATA ============================================= #
from datasets import load_dataset # datasets...kniznica Hugging Face, load_dataset pa je funcija znotraj te kniznice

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

# tu naredimo se prestevanje classov itd, to je v analizi, tu ni treba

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

# ======================================= CLEANING DATA ============================================= #
"""
Preparation for preprocessing data
"""
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer

# Download necessary resources (if not already downloaded)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

# Initialize Lemmatizer and Stemmer
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

# Initialize all sets and samples for cleaning
stop_words = set(stopwords.words('english'))
LINK_TAG = re.compile(r"<a\b[^>]*href[^>]*>")
URL = re.compile(r"<?(?:https?://|www\.)[^\s<>\"']+>?")
HTML = re.compile(r"</?[a-z!][^>]*>")
PUNCT = re.compile(r"[^\w\s]|_")


"""
Preprocesses text:
    - replacement of links can be defined (either replaces with "urltoken" or removes it)
    - returns lower-cased, lemmatized text with replaced (or removed) links, html components and punctuation
"""
def preproccess_text(text, replace_url=False):
    urltoken = " "
    if replace_url: urltoken = " urltoken "

    # Convert to lower case
    text_l = text.lower()

    # Replace links with urltoken
    text_u = LINK_TAG.sub(urltoken, text_l)
    text_u = URL.sub(urltoken, text_u)

    # Remove HTML tags and punctuation
    text_p = HTML.sub(" ", text_u)
    text_p = PUNCT.sub(" ", text_p)

    # Tokenize
    words = word_tokenize(text_p)
    # Remmove stop words
    words = [word for word in words if word not in stop_words]
    # Lemmatize
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    
    # Join the words back into a string
    preprocessed_text = ' '.join(lemmatized_words)
    return preprocessed_text   

# ========================================= ANONYMISATION =============================================== #
"""
Preparation for anonymisation
"""

stanza.download("en")
nlp = stanza.Pipeline("en", processors="tokenize,ner")

"""
Anonymises text - removes people names:
    - text has to be in original version since NER model uses upper case and punctuation to recognize names
    - returns text with names replaced with a placeholder "PERSON"
"""
def anonymise(text):
    doc = nlp(text)
    for entity in reversed(doc.entities):
        if entity.type == "PERSON":
            text = text[:entity.start_char] + "[PERSON]" + text[entity.end_char:]
    return text

# ========================================= SPLITTING DATA =============================================== #
from sklearn.model_selection import train_test_split
from pathlib import Path

"""
Splits data into train, validate and test and saves the splits for future use
"""
def split_data(data):
    # check for empty and duplicates again
    data = data[data["Email Text"] != ""]
    data = data.drop_duplicates(subset=["Email Text", "Email Type"])
    data = data.drop_duplicates(subset=["Email Type"], keep=False)

    SEED = 42

    # split data into three splits - train, validate and test
    rest, test = train_test_split(data, test_size=0.15, stratify=data["Email Type"], random_state=SEED)
    train, validate = train_test_split(rest, test_size=0.15 / 0.85, stratify=rest["Email Type"], random_state=SEED)

    # save for future use
    directory = Path("data")
    directory.mkdir(parents=True, exist_ok=True)

    train.to_parquet(directory / "train.parquet")
    validate.to_parquet(directory / "val.parquet")
    test.to_parquet(directory / "test.parquet")

    for s, split in [("train", train), ("validate", validate), ("test", test)]:
        # print the distribution
        print(s, len(split), split["Email Type"].value_counts(normalize=True).round(3).to_dict())

# EXCECUTING
# ------------------------------------------ LOAD DATASET ------------------------------------------------ #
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

# ----------------------------------------- PREPARE DATA ------------------------------------------------ #
data = prepare_data(data)
data = data[data["n_words"] <= 20_000]

# ------------------------------------------ CLEAN DATA ------------------------------------------------- #
data["processed_url"] = data["Email Text"].apply(preproccess_text, replace_url=True)
data["processed_nourl"] = data["Email Text"].apply(preproccess_text)

# ---------------------------------------- ANONYMISE DATA ----------------------------------------------- #
sample = data.sample(200, random_state=42).copy()

test = pd.DataFrame({
    "Original": sample["Email Text"],
    "Anonymized": sample["Email Text"].apply(anonymise),
}).reset_index(names="Index")
# tu naredimo test na random sample-u, to je v analizi, tu ni treba

# ------------------------------------------ SPLIT DATA ------------------------------------------------- #
# POŽENI SAMO PRVIČ
#split_data(data)