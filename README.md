# IS - detecting phishing emails
IS seminarska 2

### data
Predorocesirani podatki so shranjeni v datotekah:
    - `data/train.parquet` - train split podatkov
    - `data/validate.parquet` - validate split podatkov
    - `data/test.parquet` - test split podatkov

Na začetku vsakega taska (ali testa, poljubno) je treba zadevo naložit:
```python
from pathlib import Path

directory = Path("data")
train = pd.read_parquet(directory / "train.parquet")
val = pd.read_parquet(directory / "val.parquet")
test = pd.read_parquet(directory / "test.parquet")

# test
print(len(train_df), len(val_df), len(test_df))
```

### models

Trenirane modele iz Task2 sem shranila, da jih ni treba spet trenirat, ker to traja.

Najbolje bo delovalo, če imava enako verzijo skikit-lear in gensim knjižnice. 
Jaz sem stvar poganjala z:
```bash
Name: scikit-learn
Version: 1.9.1

Name: gensim
Version: 4.4.0
```

Ko želiš uporabljati nek natrenirani model, ga najprej naložiš:
```python
model = load_model("<IME MODELA>")
vectorizer = load_model("<IME VECTORIZERJA>")
w2v = Word2Vec.load(str(MODEL_DIR / "IME W2V MODELA"))
results = load_model("IME RESULTATA")
```

Na voljo so:
- **TF-IDF**: (za besedila z odstranjeni povezavami (`no_url`) in za besedila z nadomestnimi tokeni za povezavo (`url`))
    - Gradient Boost
    - Logistic Regression
    - Naive Bayes
    - Random Forest
    - Linear SVM
    - *Vectorizer* za `nourl` in `url`
    - *Rezultati*: pandas tabela, ki vsebuje oznako procesiranega besedila (`nourl` ali `url`), tip modela, accuracy, precision, recall, f1
- **Word2Vec**: (samo za besedila z nadomestnimi tokeni za povezave)
    - MODELE (klasifikatorji): (za vse kombinacije nastavitev CBOW/skip-gram in velikosti vektorjev 100/300)
        - Gradient Boost 
        - Logistic Regression
        - Naive Bayes
        - Random Forest
        - Linear SVM
    - MODELE (Word2Vec): (enako za vse kombinacije):
        - word2vec_CBOW_300.model: glavna datoteka s slovarjem in nastavitvami.
        - word2vec_CBOW_300.model.syn1neg.npy: vektorji besed.
        - word2vec_skip-gram_300.model.syn1neg.npy: uteži, ki jih Word2Vec potrebuje za nadaljnje učenje.
        *ZA VELIKOST 100 SO DATOTEKE DOVOLJ MAJHNE, DA GREDO V ENO*
    - *Rezultate*: pandas tabela, ki vsebuje oznako settinga (CBOW ali skip-gram), tip modela, velikosti vektorjev, accuracy, precision, recall, f1

## Shranjeni modeli

Poti so relativne glede na mapo projekta `IS-phishing`.

### TF-IDF

| Vsebina | Pot |
|---|---|
| Vektorizator (brez URL) | `saved_models/TF-IDF/nourl/vectorizer_nonurl.joblib` |
| Logistic regression (brez URL) | `saved_models/TF-IDF/nourl/TF-IDF_nourl_Logistic regression.joblib` |
| Linear SVM (brez URL) | `saved_models/TF-IDF/nourl/TF-IDF_nourl_Linear SVM.joblib` |
| Naive Bayes (brez URL) | `saved_models/TF-IDF/nourl/TF-IDF_nourl_Naive Bayes.joblib` |
| Random Forest (brez URL) | `saved_models/TF-IDF/nourl/TF-IDF_nourl_Random Forest.joblib` |
| Gradient Boosting (brez URL) | `saved_models/TF-IDF/nourl/TF-IDF_nourl_Gradient Boosting.joblib` |
| Vektorizator (token URL) | `saved_models/TF-IDF/url/vectorizer_url.joblib` |
| Logistic regression (token URL) | `saved_models/TF-IDF/url/TF-IDF_url_Logistic regression.joblib` |
| Linear SVM (token URL) | `saved_models/TF-IDF/url/TF-IDF_url_Linear SVM.joblib` |
| Naive Bayes (token URL) | `saved_models/TF-IDF/url/TF-IDF_url_Naive Bayes.joblib` |
| Random Forest (token URL) | `saved_models/TF-IDF/url/TF-IDF_url_Random Forest.joblib` |
| Gradient Boosting (token URL) | `saved_models/TF-IDF/url/TF-IDF_url_Gradient Boosting.joblib` |

### Word2Vec

| Vsebina | Pot |
|---|---|
| Model Word2Vec (CBOW, 100) | `saved_models/W2V/CBOW/100/word2vec_CBOW_100.model` |
| Logistic regression (CBOW, 100) | `saved_models/W2V/CBOW/100/w2v_CBOW_100_Logistic regression.joblib` |
| Linear SVM (CBOW, 100) | `saved_models/W2V/CBOW/100/w2v_CBOW_100_Linear SVM.joblib` |
| Naive Bayes (CBOW, 100) | `saved_models/W2V/CBOW/100/w2v_CBOW_100_Naive Bayes.joblib` |
| Random Forest (CBOW, 100) | `saved_models/W2V/CBOW/100/w2v_CBOW_100_Random Forest.joblib` |
| Gradient Boosting (CBOW, 100) | `saved_models/W2V/CBOW/100/w2v_CBOW_100_Gradient Boosting.joblib` |
| Model Word2Vec (CBOW, 300) | `saved_models/W2V/CBOW/300/word2vec_CBOW_300.model` |
| ↳ vektorji besed, naložijo se samodejno | `saved_models/W2V/CBOW/300/word2vec_CBOW_300.model.wv.vectors.npy` |
| ↳ uteži, naložijo se samodejno | `saved_models/W2V/CBOW/300/word2vec_CBOW_300.model.syn1neg.npy` |
| Logistic regression (CBOW, 300) | `saved_models/W2V/CBOW/300/w2v_CBOW_300_Logistic regression.joblib` |
| Linear SVM (CBOW, 300) | `saved_models/W2V/CBOW/300/w2v_CBOW_300_Linear SVM.joblib` |
| Naive Bayes (CBOW, 300) | `saved_models/W2V/CBOW/300/w2v_CBOW_300_Naive Bayes.joblib` |
| Random Forest (CBOW, 300) | `saved_models/W2V/CBOW/300/w2v_CBOW_300_Random Forest.joblib` |
| Gradient Boosting (CBOW, 300) | `saved_models/W2V/CBOW/300/w2v_CBOW_300_Gradient Boosting.joblib` |
| Model Word2Vec (skip-gram, 100) | `saved_models/W2V/skip-gram/100/word2vec_skip-gram_100.model` |
| Logistic regression (skip-gram, 100) | `saved_models/W2V/skip-gram/100/w2v_skip-gram_100_Logistic regression.joblib` |
| Linear SVM (skip-gram, 100) | `saved_models/W2V/skip-gram/100/w2v_skip-gram_100_Linear SVM.joblib` |
| Naive Bayes (skip-gram, 100) | `saved_models/W2V/skip-gram/100/w2v_skip-gram_100_Naive Bayes.joblib` |
| Random Forest (skip-gram, 100) | `saved_models/W2V/skip-gram/100/w2v_skip-gram_100_Random Forest.joblib` |
| Gradient Boosting (skip-gram, 100) | `saved_models/W2V/skip-gram/100/w2v_skip-gram_100_Gradient Boosting.joblib` |
| Model Word2Vec (skip-gram, 300) | `saved_models/W2V/skip-gram/300/word2vec_skip-gram_300.model` |
| ↳ vektorji besed, naložijo se samodejno | `saved_models/W2V/skip-gram/300/word2vec_skip-gram_300.model.wv.vectors.npy` |
| ↳ uteži, naložijo se samodejno | `saved_models/W2V/skip-gram/300/word2vec_skip-gram_300.model.syn1neg.npy` |
| Logistic regression (skip-gram, 300) | `saved_models/W2V/skip-gram/300/w2v_skip-gram_300_Logistic regression.joblib` |
| Linear SVM (skip-gram, 300) | `saved_models/W2V/skip-gram/300/w2v_skip-gram_300_Linear SVM.joblib` |
| Naive Bayes (skip-gram, 300) | `saved_models/W2V/skip-gram/300/w2v_skip-gram_300_Naive Bayes.joblib` |
| Random Forest (skip-gram, 300) | `saved_models/W2V/skip-gram/300/w2v_skip-gram_300_Random Forest.joblib` |
| Gradient Boosting (skip-gram, 300) | `saved_models/W2V/skip-gram/300/w2v_skip-gram_300_Gradient Boosting.joblib` |

### GloVe

| Vsebina | Pot |
|---|---|
| Logistic regression (GloVe, 100) | `saved_models/glove/glove_Logistic regression.joblib` |
| Linear SVM (GloVe, 100) | `saved_models/glove/glove_Linear SVM.joblib` |
| Naive Bayes (GloVe, 100) | `saved_models/glove/glove_Naive Bayes.joblib` |
| Random Forest (GloVe, 100) | `saved_models/glove/glove_Random Forest.joblib` |
| Gradient Boosting (GloVe, 100) | `saved_models/glove/glove_Gradient Boosting.joblib` |
| Rezultati GloVe | `saved_models/glove/results_glove.joblib` |

### Rezultati

| Vsebina | Pot |
|---|---|
| Rezultati TF-IDF | `saved_models/results_TF-IDF.joblib` |
| Rezultati Word2Vec | `saved_models/results_w2v.joblib` |

Datoteke modelov velikosti 300 morajo ostati skupaj v isti mapi in jih ne smemo preimenovati.
