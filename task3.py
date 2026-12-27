import torch
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from task1 import fun_getDataSplits_DODAJ #se ni narejena task1, ko bo se to popravi

# predpostavljam da funkcija vrne tri pandas DataFrame objekte, ki se vedno vsebujejo 
# originalna stolpca Email Text in Email Type
train_data, val_data, test_data = fun_getDataSplits_DODAJ() # SPREMENI

# 1. ZERO SHOT BASELINE
# random_state=42 zagotavlja ponovljivost eksperimenta...pri obeh naborih kandidatnih oznak 
# bova uporabili popolnoma enak vzorec!
zero_shot_data = test_data.sample(n=500, random_state=42)

texts = zero_shot_data["Email Text"].tolist() # 500 elektronskih sporocil
true_labels = zero_shot_data["Email Type"].tolist() # 500 dejanskih oznak sporocil

# nalaganje predhodno naučenega modela
device = "mps" if torch.backends.mps.is_available() else "cpu"

"""
funkcija pipeline() poskrbi za nalaganje modela, tokenizerja, tokenizacijo vhodnega besedila, 
izvajanje modela in interpretacijo izhodnih rezultatov
modela torej na tej tocki ne uciva
"""
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=device
)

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


# TEST na enem sporocilu
result = classifier(
    texts[0],
    candidate_labels=labels_1
)

prediction = result["labels"][0]
print("True label:", true_labels[0])
print("Predicted label:", prediction)
print("Score:", result["scores"][0])
# end TEST

prediction = result["labels"][0] # kaj je to???

# KLASIFIKACIJA VSEH 500 sporocil
def zero_shot_classification(texts, candidate_labels):
    predictions = []
    phishing_scores = []

    for text in texts:
        result = classifier(
            text,
            candidate_labels=candidate_labels
        )

        prediction = result["labels"][0]

        if prediction == candidate_labels[0]:
            predictions.append("Phishing Email")
        else:
            predictions.append("Safe Email")

        # pridobimo oceno za phishing razred
        phishing_index = result["labels"].index(candidate_labels[0])
        phishing_scores.append(result["scores"][phishing_index])

    return predictions, phishing_scores


predictions_1, phishing_scores_1 = zero_shot_classification(texts, labels_1)
predictions_2, phishing_scores_2 = zero_shot_classification(texts, labels_2)
"""
"BART-ov zero-shot pipeline samodejno krajša predolga vhodna besedila, da skupaj s 
hipotezo ustrezajo omejitvi modela. Ker navodila omenjajo krajšanje besedil kot na vajah, 
bova pred končno izvedbo preverila še, kako ste to počeli tam."
"""

def evaluate(true_labels, predictions):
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
        )
    }


results_1 = evaluate(true_labels, predictions_1)
results_2 = evaluate(true_labels, predictions_2)

print(results_1)
print(results_2)

results = pd.DataFrame(
    [results_1, results_2],
    index=["Labels 1", "Labels 2"]
)

print(results)

# razlika
difference = results.loc["Labels 2"] - results.loc["Labels 1"]
print(difference)

# SHRANJEVANJE REZULTATOU
zero_shot_data = zero_shot_data.copy()

zero_shot_data["Prediction 1"] = predictions_1
zero_shot_data["Prediction 2"] = predictions_2

zero_shot_data["Phishing Score 1"] = phishing_scores_1
zero_shot_data["Phishing Score 2"] = phishing_scores_2

zero_shot_data.to_csv("zero_shot_predictions.csv", index=False)

results.to_csv("zero_shot_metrics.csv")