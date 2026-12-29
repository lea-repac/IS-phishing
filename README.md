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

# recimo:
vectorizer = load_model("TF-IDF/tuned/tuned_vectorizer_Linear_SVM")
svm = load_model("TF-IDF/tuned/tuned_Linear_SVM")
w2v = load_model("W2V/CBOW/300/word2vec_CBOW_300.model")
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

| Vsebina | Ime za `load_model` |
|---|---|
| Vektorizator (brez URL) | `TF-IDF/nourl/vectorizer_nonurl` |
| Logistic regression (brez URL) | `TF-IDF/nourl/TF-IDF_nourl_Logistic regression` |
| Linear SVM (brez URL) | `TF-IDF/nourl/TF-IDF_nourl_Linear SVM` |
| Naive Bayes (brez URL) | `TF-IDF/nourl/TF-IDF_nourl_Naive Bayes` |
| Random Forest (brez URL) | `TF-IDF/nourl/TF-IDF_nourl_Random Forest` |
| Gradient Boosting (brez URL) | `TF-IDF/nourl/TF-IDF_nourl_Gradient Boosting` |
| Vektorizator (token URL) | `TF-IDF/url/vectorizer_url` |
| Logistic regression (token URL) | `TF-IDF/url/TF-IDF_url_Logistic regression` |
| Linear SVM (token URL) | `TF-IDF/url/TF-IDF_url_Linear SVM` |
| Naive Bayes (token URL) | `TF-IDF/url/TF-IDF_url_Naive Bayes` |
| Random Forest (token URL) | `TF-IDF/url/TF-IDF_url_Random Forest` |
| Gradient Boosting (token URL) | `TF-IDF/url/TF-IDF_url_Gradient Boosting` |

### TF-IDF z izbranimi hiperparametri

Vsak model potrebuje svoj vektorizator.

| Vsebina | Ime za `load_model` |
|---|---|
| Logistic regression | `TF-IDF/tuned/tuned_Logistic_regression` |
| Vektorizator za Logistic regression | `TF-IDF/tuned/tuned_vectorizer_Logistic_regression` |
| Linear SVM | `TF-IDF/tuned/tuned_Linear_SVM` |
| Vektorizator za Linear SVM | `TF-IDF/tuned/tuned_vectorizer_Linear_SVM` |
| Časi učenja | `TF-IDF/tuned/train_times` |

### Word2Vec

| Vsebina | Ime za `load_model` |
|---|---|
| Model Word2Vec (CBOW, 100) | `W2V/CBOW/100/word2vec_CBOW_100.model` |
| Logistic regression (CBOW, 100) | `W2V/CBOW/100/w2v_CBOW_100_Logistic regression` |
| Linear SVM (CBOW, 100) | `W2V/CBOW/100/w2v_CBOW_100_Linear SVM` |
| Naive Bayes (CBOW, 100) | `W2V/CBOW/100/w2v_CBOW_100_Naive Bayes` |
| Random Forest (CBOW, 100) | `W2V/CBOW/100/w2v_CBOW_100_Random Forest` |
| Gradient Boosting (CBOW, 100) | `W2V/CBOW/100/w2v_CBOW_100_Gradient Boosting` |
| Model Word2Vec (CBOW, 300) | `W2V/CBOW/300/word2vec_CBOW_300.model` |
| Logistic regression (CBOW, 300) | `W2V/CBOW/300/w2v_CBOW_300_Logistic regression` |
| Linear SVM (CBOW, 300) | `W2V/CBOW/300/w2v_CBOW_300_Linear SVM` |
| Naive Bayes (CBOW, 300) | `W2V/CBOW/300/w2v_CBOW_300_Naive Bayes` |
| Random Forest (CBOW, 300) | `W2V/CBOW/300/w2v_CBOW_300_Random Forest` |
| Gradient Boosting (CBOW, 300) | `W2V/CBOW/300/w2v_CBOW_300_Gradient Boosting` |
| Model Word2Vec (skip-gram, 100) | `W2V/skip-gram/100/word2vec_skip-gram_100.model` |
| Logistic regression (skip-gram, 100) | `W2V/skip-gram/100/w2v_skip-gram_100_Logistic regression` |
| Linear SVM (skip-gram, 100) | `W2V/skip-gram/100/w2v_skip-gram_100_Linear SVM` |
| Naive Bayes (skip-gram, 100) | `W2V/skip-gram/100/w2v_skip-gram_100_Naive Bayes` |
| Random Forest (skip-gram, 100) | `W2V/skip-gram/100/w2v_skip-gram_100_Random Forest` |
| Gradient Boosting (skip-gram, 100) | `W2V/skip-gram/100/w2v_skip-gram_100_Gradient Boosting` |
| Model Word2Vec (skip-gram, 300) | `W2V/skip-gram/300/word2vec_skip-gram_300.model` |
| Logistic regression (skip-gram, 300) | `W2V/skip-gram/300/w2v_skip-gram_300_Logistic regression` |
| Linear SVM (skip-gram, 300) | `W2V/skip-gram/300/w2v_skip-gram_300_Linear SVM` |
| Naive Bayes (skip-gram, 300) | `W2V/skip-gram/300/w2v_skip-gram_300_Naive Bayes` |
| Random Forest (skip-gram, 300) | `W2V/skip-gram/300/w2v_skip-gram_300_Random Forest` |
| Gradient Boosting (skip-gram, 300) | `W2V/skip-gram/300/w2v_skip-gram_300_Gradient Boosting` |

### GloVe

| Vsebina | Ime za `load_model` |
|---|---|
| Logistic regression (GloVe, 100) | `glove/glove_Logistic regression` |
| Linear SVM (GloVe, 100) | `glove/glove_Linear SVM` |
| Naive Bayes (GloVe, 100) | `glove/glove_Naive Bayes` |
| Random Forest (GloVe, 100) | `glove/glove_Random Forest` |
| Gradient Boosting (GloVe, 100) | `glove/glove_Gradient Boosting` |

### Rezultati

| Vsebina | Ime za `load_model` |
|---|---|
| Rezultati TF-IDF | `results_TF-IDF` |
| Rezultati Word2Vec | `results_w2v` |
| Rezultati GloVe | `glove/results_glove` |

Modela Word2Vec velikosti 300 imata poleg `.model` še datoteki `.model.wv.vectors.npy` in `.model.syn1neg.npy`. Ostati morata v isti mapi in ju ne smemo preimenovati. `load_model` ju naloži samodejno.
