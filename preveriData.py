import pandas as pd

test_data = pd.read_parquet("data/test.parquet")

# Dimenzije podatkov
print("Shape:", test_data.shape)

# Imena stolpcev
print("\nColumns:")
print(test_data.columns)

# Porazdelitev razredov
print("\nClass distribution:")
print(test_data["Email Type"].value_counts())

# Delezi razredov
print("\nClass proportions:")
print(test_data["Email Type"].value_counts(normalize=True))

# Manjkajoci podatki
print("\nMissing values:")
print(test_data.isna().sum())

# Prazna sporocila
print("\nEmpty emails:")
print((test_data["Email Text"].str.strip() == "").sum())

# Podvojena sporocila
print("\nDuplicates:")
print(test_data["Email Text"].duplicated().sum())

print("==============================================")
# Dolzine sporocil
print("\nEmail lengths:")
print(test_data["Email Text"].str.split().str.len().describe())

train_data = pd.read_parquet("data/train.parquet")
val_data = pd.read_parquet("data/val.parquet")

print("Train shape:", train_data.shape)
print("Validation shape:", val_data.shape)
print("Test shape:", test_data.shape)

train_texts = set(train_data["Email Text"])
val_texts = set(val_data["Email Text"])
test_texts = set(test_data["Email Text"])

print("\nkoliko je prekrivanj v razlicnih mnozicah (mora biti 0 oz zelo blizu)")
print("Train-Val overlap:", len(train_texts & val_texts))
print("Train-Test overlap:", len(train_texts & test_texts))
print("Val-Test overlap:", len(val_texts & test_texts))