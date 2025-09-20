# app.py
from flask import Flask, render_template, request, redirect, url_for
from pymongo import MongoClient
import pickle
import pandas as pd
import os

app = Flask(__name__)

# ---------- Load saved ML model + objects ----------
BASE = os.path.dirname(__file__)
model_path = os.path.join(BASE, "model.pkl")
with open(model_path, "rb") as f:
    data = pickle.load(f)

# Expecting these keys after running the provided train_model.py
model = data.get("model")
le_X = data.get("le_X")
le_y = data.get("le_y")
concern_to_products = data.get("concern_to_products", {})

print("Loaded model.pkl. le_X classes:", getattr(le_X, "classes_", None))
print("Loaded model.pkl. le_y classes:", getattr(le_y, "classes_", None))
print("Loaded model.pkl. concerns count:", len(concern_to_products))

# ---------- Load CSV (optional, used if you want full df access) ----------
csv_path = os.path.join(BASE, "data", "Skinpro.csv")
if os.path.exists(csv_path):
    products_df = pd.read_csv(csv_path)
else:
    products_df = None

# ---------- MongoDB (unchanged) ----------
client = MongoClient("mongodb://localhost:27017/")
db = client["skincareDB"]
users_collection = db["users"]

# ---------- ROUTES ----------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("emailName")
        email = request.form.get("email")
        password = request.form.get("emailPassword")
        if name and email:
            users_collection.insert_one({"name": name, "email": email, "password": password})
        return redirect(url_for("quiz"))
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")
        user = users_collection.find_one({"email": email, "password": password})
        if user:
            return redirect(url_for("quiz"))
        else:
            return render_template("login.html", error="Invalid email or password")
    return render_template("login.html", error=None)

@app.route("/quiz", methods=["GET", "POST"])
def quiz():
    if request.method == "POST":
        # Raw user inputs
        skin_type_raw = request.form.get("skin_type", "").strip()
        # user may also select concerns in the form; treat as override if provided
        concerns_selected = request.form.getlist("concern")  # e.g. ['acne','spots']

        skin_norm = skin_type_raw.lower().strip() if skin_type_raw else ""
        concerns_norm = [c.lower().strip() for c in concerns_selected if c and c.strip()]

        products = []
        predicted_concern_norm = None

        # If user explicitly selected concerns, use those to fetch products
        if concerns_norm:
            # gather products for each selected concern
            for c in concerns_norm:
                prod_list = concern_to_products.get(c, [])
                if prod_list:
                    products.extend(prod_list)
            # display a joined concern string for the template
            display_concern = ", ".join([c.title() for c in concerns_norm])
        else:
            # ML path: predict concern from skin type
            try:
                # ensure le_X exists and skin_norm is in its classes
                if le_X is None or model is None or le_y is None:
                    raise RuntimeError("ML objects (le_X/model/le_y) not loaded from model.pkl")

                # transform expecting normalized value present in encoder
                X_enc = le_X.transform([skin_norm]).reshape(-1, 1)
                pred = model.predict(X_enc)[0]
                predicted_concern_norm = le_y.inverse_transform([pred])[0]  # normalized concern (lowercased)
                products = concern_to_products.get(predicted_concern_norm, [])
                display_concern = predicted_concern_norm.title()
            except ValueError as ve:
                # skin type not seen by encoder
                print("ValueError during transform/predict:", ve)
                # fallback: show some popular products (concern_to_products first few)
                all_products = []
                for lst in concern_to_products.values():
                    all_products.extend(lst)
                products = all_products[:6]  # top 6 as fallback
                display_concern = "Fallback Recommendations"
            except Exception as e:
                print("Error during ML predict:", e)
                products = []
                display_concern = "N/A"

        # If no products found, fallback to concern-only or random few
        if not products:
            # try to fallback to concern_to_products by predicted_concern_norm if available
            if predicted_concern_norm:
                products = concern_to_products.get(predicted_concern_norm, [])
            # last-resort: sample a few products from the CSV (if available)
            if not products and products_df is not None and not products_df.empty:
                products = products_df.sample(min(6, len(products_df))).to_dict(orient="records")

        # pass to template (display skin type title-cased)
        return render_template("result.html",
                               skin_type=skin_type_raw.title(),
                               concern=display_concern,
                               products=products)

    # GET
    return render_template("quiz.html")

if __name__ == "__main__":
    app.run(debug=True)
