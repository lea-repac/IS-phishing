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

directory = Path("splits")

train_df = pd.read_parquet(directory / "train.parquet")
val_df = pd.read_parquet(directory / "val.parquet")
test_df = pd.read_parquet(directory / "test.parquet")

# test
print(len(train_df), len(val_df), len(test_df))
```