# import libraries
import numpy as np
import pandas as pd
import nltk
import string
import re
import stanza
import gensim

"""
DATA:
-> labels: Email Type, Email Text, n_words, processed_url, processed_nourl
-> splits: Train, Validate, Test
"""

from pathlib import Path
# ======================================= LOADING DATA ============================================= #
directory = Path("data")
train = pd.read_parquet(directory / "train.parquet")
val = pd.read_parquet(directory / "val.parquet")
test = pd.read_parquet(directory / "test.parquet")

# correct/anticipated response
y_train = train["Email Type"] == "Phishing Email"
y_val = val["Email Type"] == "Phishing Email"

# ================================================================================================== #

from sklearn.feature_extraction.text import TfidfVectorizer

# ==================================== TEXT VECTORISATION =========================================== #
# text to numerical feature conversation
vectorizer_url = TfidfVectorizer(min_df=2, max_features=20_000) 
#min_df - izpusti besede, ki se pojavijo le v enem mailu
#max_features obdrži najpogostejših 20 000 
vectorizer_nourl = TfidfVectorizer(min_df=2, max_features=20_000)

# learn and transfrom
X_trainURL = vectorizer_url.fit_transform(train['processed_url'])
X_trainNOURL = vectorizer_nourl.fit_transform(train['processed_nourl'])

# only transfrom
X_valURL = vectorizer_url.transform(val['processed_url'])
X_valNOURL = vectorizer_nourl.transform(val['processed_nourl'])
# ================================================================================================== #

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ====================================== PREPARE MODELS ============================================ #
SEED = 42

logistic_model = LogisticRegression(max_iter=1000) # max iterations when calculating weights
linSVM_model = LinearSVC(random_state=SEED) 
nb_model = MultinomialNB()
rf_model = RandomForestClassifier(n_estimators=200, random_state=SEED) # number of trees
gb_model = GradientBoostingClassifier(random_state=SEED)

# also save all models in a dictionary for easier analyzing

models = {
    "Logistic regression" : logistic_model,
    "Linear SVM" : linSVM_model,
    "Naive Bayes" : nb_model,
    "Random Forest" : rf_model,
    "Gradient Boosting" : gb_model
}
# ================================================================================================== #

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# ======================================= TRAIN MODELS ============================================= #
results = []

for name, model in models.items():
    # FIRST TRAIN FOR NOURL
    # classify on X_trainNOURL for y_train
    model.fit(X_trainNOURL, y_train)
    # predict for validation split
    prediction = model.predict(X_valNOURL)

    results.append({
        "text": "processed_nourl", 
        "model": model,
        "accuracy": accuracy_score(y_val, prediction),
        "precision": precision_score(y_val, prediction),
        "recall": recall_score(y_val, prediction),
        "f1": f1_score(y_val, prediction),
    })
#prikaz v analizi
# ================================================================================================== #

from gensim.models import Word2Vec
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB
# ========================================= WORD2VEC =============================================== #

"""
For a mail, returns the average of its word vectors
    - tokens (of an email)
    - word2vec - trained model 
"""
def averageWV(tokens, word2vec):
    #word2vec.wv[word] - word vector of word 
    vectors = [word2vec.wv[word] for word in tokens if word in word2vec.wv]
    if not vectors: return np.zeros(word2vec.vector_size) #if we can't find any word vector, return an empty one
    return np.mean(vectors, axis=0) # return mean po stolpcih

# word2vec needs list of words
train_tokens = [text.split() for text in train['processed_url']]
val_tokens = [text.split() for text in val['processed_url']]

w2v_classifiers = {name: clone(m) for name, m in models.items()}
w2v_classifiers["Naive Bayes"] = GaussianNB()

w2v_models = {}
w2v_results = []

for sg, setting in [(0, "CBOW"), (1, "skip-gram")]:
    for size in [100, 300]:
        # Train word2vec on train data
        w2v = Word2Vec(train_tokens, 
                       vector_size=size, 
                       sg=sg, window=5, 
                       min_count=2,
                       epochs=10,
                       seed=SEED,
                       workers=1)
        
        # add model to dictionary
        w2v_models[setting] = w2v

        # represent emails as average of word vectors
        X_train = []
        for t in train_tokens:
            vec = averageWV(t, w2v)
            X_train.append(vec)
        X_train = np.array(X_train)

        X_val = []
        for t in val_tokens:
            vec = averageWV(t, w2v)
            X_val.append(vec)
        X_val = np.array(X_val)

        #classify with different classifiers:
        for name, clf in w2v_classifiers.items():
            # classify (clone makes a copy of the model so TF-IDF is unchanged)
            clf = clone(clf).fit(X_train, y_train)
            # predict for validation split
            prediction = clf.predict(X_val)
            # save results
            w2v_results.append({
                "setting": setting,
                "model": name,
                "accuracy": accuracy_score(y_val, prediction),
                "precision": precision_score(y_val, prediction),
                "recall": recall_score(y_val, prediction),
                "f1": f1_score(y_val, prediction),
            })

w2v_results = pd.DataFrame(w2v_results)
# ================================================================================================== #