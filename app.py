from flask import Flask, render_template, request, redirect, url_for
from pymongo import MongoClient
import pickle
import numpy as np

app = Flask(__name__)

# Load ML model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["skincareDB"]
users_collection = db["users"]

# Label → Recommendation mapping
recommendations = {
    0: "Foaming Cleanser (best for oily/acne skin)",
    1: "Oil-Free Moisturizer",
    2: "Hydrating Cream (for dry skin)",
    3: "Soothing Aloe Gel (for sensitive skin)"
}

@app.route("/")
def home():
    return redirect(url_for("register"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        user = {
            "name": request.form["name"],
            "email": request.form["email"],
            "phone": request.form["phone"]
        }
        users_collection.insert_one(user)  # Save user in MongoDB
        return redirect(url_for("quiz"))
    return render_template("register.html")

@app.route("/quiz", methods=["GET", "POST"])
def quiz():
    if request.method == "POST":
        # Get quiz answers
        skin_type = int(request.form["skin_type"])  # 0 oily, 1 dry, 2 sensitive
        acne = int(request.form["acne"])            # 0 no, 1 yes
        oiliness = int(request.form["oiliness"])    # 0 no, 1 yes

        features = np.array([[skin_type, acne, oiliness]])
        pred = model.predict(features)[0]
        result = recommendations[pred]

        return render_template("result.html", result=result)
    return render_template("quiz.html")

if __name__ == "__main__":
    app.run(debug=True)
