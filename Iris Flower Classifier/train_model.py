"""
train_model.py
--------------
Run this once to train the Logistic Regression model and save it to disk.
The saved files (model/iris_model.pkl and model/scaler.pkl) are then loaded
by the FastAPI app at startup — so the app never re-trains on every request.

Usage:
    python train_model.py
"""

import os
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ── 1. Load data ──────────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target

# ── 2. Split ──────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. Scale ──────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit only on training data
X_test_scaled  = scaler.transform(X_test)

# ── 4. Train ──────────────────────────────────────────────────────────────────
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train_scaled, y_train)

# ── 5. Quick accuracy check ───────────────────────────────────────────────────
acc = accuracy_score(y_test, model.predict(X_test_scaled))
print(f"Test accuracy: {acc * 100:.2f}%")

# ── 6. Save both artefacts ────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,  "model/iris_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("Saved → model/iris_model.pkl")
print("Saved → model/scaler.pkl")
