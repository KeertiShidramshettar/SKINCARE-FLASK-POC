import pickle
from sklearn.linear_model import LogisticRegression
import numpy as np

# Dummy dataset
# X = [skin_type, acne, oiliness]
# skin_type: 0 oily, 1 dry, 2 sensitive
X = np.array([
    [0, 1, 1],  # oily + acne → cleanser
    [0, 0, 1],  # oily only → oil-free moisturizer
    [1, 0, 0],  # dry → hydrating cream
    [1, 1, 0],  # dry + acne → gentle cleanser
    [2, 0, 0],  # sensitive → soothing gel
])
y = np.array([0, 1, 2, 0, 3])  # product categories

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")
