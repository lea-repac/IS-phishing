import torch
import time
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score

"""
pri Task1 je data supr razdeljen, pomembno je to, da se sporocila med train_texts, val_texts in test_texts
ne prekrivajo. Zeliva zagotoviti, da lahkpo uspesnost modela oceniva tako, da ga preveriva na mnozici
ki ne usebuje podatkov, ki jih je med training procesom ze videl. 
"""

# nalaganje prej pripravljenih podatkov: 
train_data = pd.read_parquet("data/train.parquet")
val_data = pd.read_parquet("data/val.parquet")
test_data = pd.read_parquet("data/test.parquet")

# 1. ZERO SHOT BASELINE
# random_state=42 zagotavlja ponovljivost eksperimenta...pri obeh naborih kandidatnih oznak 
# bova uporabili popolnoma enak vzorec!
zero_shot_data = test_data.sample(n=500, random_state=42) # uzameva random 500 sporocil iz test_data

print("Class distribution in selected sample:")
print(zero_shot_data["Email Type"].value_counts())

texts = zero_shot_data["Email Text"].tolist() # 500 elektronskih sporocil
true_labels = zero_shot_data["Email Type"].tolist() # 500 dejanskih oznak sporocil

# nalaganje predhodno naucenega modela
device = "cpu"
print("Using device:", device)
print("\n")

"""
funkcija pipeline() poskrbi za nalaganje modela, tokenizerja, tokenizacijo vhodnega besedila, 
izvajanje modela in interpretacijo izhodnih rezultatov
modela torej na tej tocki ne uciva
"""
start_loading = time.perf_counter() # zelim izmeriti tudi cas

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=device
)

loading_time = time.perf_counter() - start_loading
print("Model loading time:", loading_time, "seconds")

# dodajanje kandidatnih oznak (vsaj dve)
labels_1 = [
    "phishing email",
    "legitimate email"
]
# ali pa...
labels_2 = [
    "a deceptive email intended to steal sensitive information",
    "a safe and trustworthy email"
]
"""
s tem bova preverili ali natancnejsi semanticni opis razreda vpliva na 
uspesnost klasifikacije
"""


# KLASIFIKACIJA VSEH 500 sporocil
def zero_shot_classification(texts, candidate_labels):
    predictions = []
    phishing_scores = []
    execution_times = []

    for i, text in enumerate(texts):
        print(f"Classifying email {i+1}/{len(texts)}")

        start = time.perf_counter()

        result = classifier(
            text,
            candidate_labels=candidate_labels
        )

        execution_time = time.perf_counter() - start
        execution_times.append(execution_time)

        prediction = result["labels"][0]

        if prediction == candidate_labels[0]:
            predictions.append("Phishing Email")
        else:
            predictions.append("Safe Email")

        # pridobimo oceno za phishing razred
        phishing_index = result["labels"].index(candidate_labels[0])
        phishing_scores.append(result["scores"][phishing_index])

    return predictions, phishing_scores, execution_times


#predictions_1, phishing_scores_1 = zero_shot_classification(texts, labels_1)
#predictions_2, phishing_scores_2 = zero_shot_classification(texts, labels_2)

# Klasifikacija s prvim naborom oznak
print("\nStarting classification with Labels 1")
start_1 = time.perf_counter()
predictions_1, phishing_scores_1, execution_times_1 = zero_shot_classification(texts, labels_1)
time_1 = time.perf_counter() - start_1
print("Labels 1 execution time:", time_1, "seconds")


# Klasifikacija z drugim naborom oznak
print("\nStarting classification with Labels 2")
start_2 = time.perf_counter()
predictions_2, phishing_scores_2, execution_times_2 = zero_shot_classification(texts, labels_2)
time_2 = time.perf_counter() - start_2
print("Labels 2 execution time:", time_2, "seconds")


"""
"BART-ov zero-shot pipeline samodejno krajša predolga vhodna besedila, da skupaj s 
hipotezo ustrezajo omejitvi modela. Ker navodila omenjajo krajšanje besedil kot na vajah, 
bova pred končno izvedbo preverila še, kako ste to počeli tam."

TP...Phishing, pravilno prepoznan kot phishing
TN...Varno sporocilo, pravilno prepoznano kot varno
FP...Varno sporocilo, napačno označeno kot phishing
FN...Phishing, napačno oznacen kot varno sporocilo
"""

def evaluate(true_labels, predictions, phishing_scores):

    tn, fp, fn, tp = confusion_matrix(
        true_labels,
        predictions,
        labels=["Safe Email", "Phishing Email"]
    ).ravel()

    binary_labels = [
        1 if label == "Phishing Email" else 0
        for label in true_labels
    ]

    return {
        "accuracy": accuracy_score(true_labels, predictions),

        "precision": precision_score(
            true_labels, predictions,
            pos_label="Phishing Email",
            zero_division=0
        ),

        "recall": recall_score(
            true_labels, predictions,
            pos_label="Phishing Email",
            zero_division=0
        ),

        "f1": f1_score(
            true_labels, predictions,
            pos_label="Phishing Email",
            zero_division=0
        ),

        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,

        "roc_auc": roc_auc_score(
            binary_labels, phishing_scores
        ),

        "average_precision": average_precision_score(
            binary_labels, phishing_scores
        )
    }


results_1 = evaluate(true_labels, predictions_1, phishing_scores_1)
results_2 = evaluate(true_labels, predictions_2, phishing_scores_2)

print(results_1)
print(results_2)

results = pd.DataFrame(
    [results_1, results_2],
    index=["Labels 1", "Labels 2"]
)

results["Execution Time (s)"] = [time_1, time_2]

results["Mean Time per Email (s)"] = [
    sum(execution_times_1) / len(execution_times_1),
    sum(execution_times_2) / len(execution_times_2)
]

print(results)

# razlika
difference = results.loc["Labels 2"] - results.loc["Labels 1"]
print(difference)


# SHRANJEVANJE REZULTATOU
zero_shot_data = zero_shot_data.copy()

# originalni indeks sporocila v testni mnozici
zero_shot_data["Test Index"] = zero_shot_data.index

# napovedani razredi
zero_shot_data["Prediction 1"] = predictions_1
zero_shot_data["Prediction 2"] = predictions_2

# ocene pripadnosti phishing razredu
zero_shot_data["Phishing Score 1"] = phishing_scores_1
zero_shot_data["Phishing Score 2"] = phishing_scores_2

# cas klasifikacije posameznega sporocila
zero_shot_data["Execution Time 1 (s)"] = execution_times_1
zero_shot_data["Execution Time 2 (s)"] = execution_times_2

# pravilnost napovedi
zero_shot_data["Correct 1"] = (
    zero_shot_data["Email Type"] == zero_shot_data["Prediction 1"]
)

zero_shot_data["Correct 2"] = (
    zero_shot_data["Email Type"] == zero_shot_data["Prediction 2"]
)

# ali se modela pri razlicnih oznakah strinjata
zero_shot_data["Agreement"] = (
    zero_shot_data["Prediction 1"] == zero_shot_data["Prediction 2"]
)

# shranjevanje posameznih napovedi
zero_shot_data.to_csv("zero_shot_predictions.csv", index=False)

# shranjevanje metrik
results.to_csv("zero_shot_metrics.csv")

# shranjevanje razlik med metrikami
difference.to_csv("zero_shot_difference.csv")

# shranjevanje nastavitev eksperimenta
experiment = pd.DataFrame([{
    "Model": "facebook/bart-large-mnli",
    "Device": device,
    "Sample Size": len(texts),
    "Random State": 42,
    "Phishing Label 1": labels_1[0],
    "Safe Label 1": labels_1[1],
    "Phishing Label 2": labels_2[0],
    "Safe Label 2": labels_2[1],
    "Model Loading Time (s)": loading_time,
    "Safe Emails": true_labels.count("Safe Email"),
    "Phishing Emails": true_labels.count("Phishing Email"),
    "PyTorch Version": torch.__version__
}])

experiment.to_csv("zero_shot_experiment.csv", index=False)

print("\nAll results successfully saved.")