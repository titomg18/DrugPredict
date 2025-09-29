# train_model.py
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "drug200.csv")
OUT_IMG = os.path.join(BASE_DIR, "static", "img", "decision_tree.png")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
ENC_PATH = os.path.join(BASE_DIR, "encoders.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.txt")

# buat folder jika belum ada
os.makedirs(os.path.join(BASE_DIR, "static", "img"), exist_ok=True)

# Load
df = pd.read_csv(DATA_PATH)
feature_cols = ['Age', 'Sex', 'BP', 'Cholesterol', 'Na_to_K']
target_col = 'Drug'

X = df[feature_cols].copy()
y = df[target_col].copy()

# Encode kategorikal
encoders = {}
for col in X.select_dtypes(include=['object', 'category']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = ("feature", le)

le_target = LabelEncoder()
y_enc = le_target.fit_transform(y.astype(str))
encoders[target_col] = ("target", le_target)

# Handle missing
for c in X.columns:
    if X[c].isna().any():
        if np.issubdtype(X[c].dtype, np.number):
            X[c].fillna(X[c].median(), inplace=True)
        else:
            X[c].fillna(X[c].mode().iloc[0], inplace=True)

# Split & train
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Eval
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le_target.classes_, zero_division=0)

# Simpan metrics
with open(METRICS_PATH, "w") as f:
    f.write(f"Features: {feature_cols}\n")
    f.write(f"Target: {target_col}\n\n")
    f.write(f"Accuracy: {acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Visualisasi pohon
plt.figure(figsize=(14,10))
plot_tree(clf, feature_names=feature_cols, class_names=list(le_target.classes_), filled=True, fontsize=10)
plt.savefig(OUT_IMG, bbox_inches="tight")
plt.close()

# Simpan model & encoders
joblib.dump(clf, MODEL_PATH)
joblib.dump(encoders, ENC_PATH)

print("Training selesai.")
print("Accuracy:", acc)
print("Model dan file metrik tersimpan.")
