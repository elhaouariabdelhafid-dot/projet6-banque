from hashlib import sha256
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
source = root / "data" / "raw" / "credit_default.xls"

# La deuxième ligne du fichier Excel contient les noms des colonnes.
df = pd.read_excel(source, header=1, engine="xlrd")
df.columns = df.columns.str.strip()
df = df.rename(columns={"default payment next month": "default"})

required = {"ID", "LIMIT_BAL", "SEX", "PAY_0", "BILL_AMT1", "PAY_AMT1", "default"}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(f"Colonnes manquantes : {sorted(missing_columns)}")

print("Dimensions :", df.shape)
print("Identifiants clients uniques :", df["ID"].nunique())
print("Valeurs manquantes :", df.isna().sum().sum())

assert df.shape == (30000, 25), "Dimensions inattendues"
assert df["ID"].is_unique, "Identifiants clients dupliqués"
assert not df.isna().any().any(), "Le tableau contient des valeurs manquantes"
assert set(df["default"].unique()) == {0, 1}, "Valeurs inattendues dans la cible"
assert set(df["SEX"].unique()) == {1, 2}, "Valeurs inattendues dans SEX"

print("\nRépartition de la cible (0 = sans défaut, 1 = défaut) :")
print(df["default"].value_counts().sort_index().to_string())

print("\nNombre de clients par groupe et par cible :")
print(pd.crosstab(df["SEX"], df["default"], margins=True))

df["SEX"] = df["SEX"].map({1: 0, 2: 1})
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

df = pd.get_dummies(
    df, columns=["EDUCATION", "MARRIAGE"], dtype=int
)
df["default"] = df.pop("default")
df = df.drop(columns="ID")
output = root / "data" / "processed" / "credit.csv"
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)



print("\nSHA-256 du fichier source :", sha256(source.read_bytes()).hexdigest())
print("Vérification réussie.")
print("CSV créé :", output)
