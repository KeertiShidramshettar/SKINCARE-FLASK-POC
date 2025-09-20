# train_model.py
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import os

BASE = os.path.dirname(__file__)
csv_path = os.path.join(BASE, "data", "Skinpro.csv")

# --- Load data ---
df = pd.read_csv(csv_path)

# keep original display columns, but add normalized columns for encoding/lookups
df['skin_norm'] = df['Skin type'].astype(str).str.lower().str.strip()
df['concern_norm'] = df['Concern'].astype(str).str.lower().str.strip()

# --- Encoders & model (train on normalized columns) ---
le_X = LabelEncoder()
le_X.fit(df['skin_norm'])

le_y = LabelEncoder()
le_y.fit(df['concern_norm'])

X = le_X.transform(df['skin_norm']).reshape(-1, 1)
y = le_y.transform(df['concern_norm'])

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# --- Build mapping: concern_norm -> list of product dicts (with original display fields) ---
concern_to_products = df.groupby('concern_norm').apply(lambda g: g.to_dict(orient='records')).to_dict()

# --- Save everything into model.pkl ---
model_path = os.path.join(BASE, "model.pkl")
with open(model_path, "wb") as f:
    pickle.dump({
        "model": model,
        "le_X": le_X,
        "le_y": le_y,
        "concern_to_products": concern_to_products
    }, f)

# --- Quick report to console ---
print(f"✅ Trained model saved to: {model_path}")
print("Available skin types (normalized):", list(le_X.classes_))
print("Available concerns (normalized):", list(le_y.classes_))
print("Number of concern groups:", len(concern_to_products))
for k, v in list(concern_to_products.items())[:5]:
    print(f" - {k}: {len(v)} products")
