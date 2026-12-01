import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("Lab10/bank/bank.csv", sep=";")

numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

def build(depth):
    prep = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([
        ("prepare", prep),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
    ])

results = {}
for depth in (4, 8):
    model = build(depth)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    p = round(precision_score(y_test, predicted, zero_division=0), 3)
    r = round(recall_score(y_test, predicted, zero_division=0), 3)
    f = round(f1_score(y_test, predicted, zero_division=0), 3)
    a = round(roc_auc_score(y_test, probability), 3)
    results[depth] = (f, a)
    print(f"=== Depth {depth} ===")
    print("Confusion matrix:\n", confusion_matrix(y_test, predicted))
    print("Precision:", p)
    print("Recall:   ", r)
    print("F1-score: ", f)
    print("ROC-AUC:  ", a)
    print()

print("Comparison table")
print("depth | F1-score | ROC-AUC")
print("------|----------|--------")
for depth, (f, a) in results.items():
    print(f"{depth:<5} | {f:<8} | {a}")

f4, f8 = results[4][0], results[8][0]
if f4 > f8:
    print(f"\nDepth 4 has the better test F1 ({f4} vs {f8}).")
elif f8 > f4:
    print(f"\nDepth 8 has the better test F1 ({f8} vs {f4}).")
else:
    print(f"\nBoth depths have the same test F1 ({f4}).")