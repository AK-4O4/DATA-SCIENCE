import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("Lab10/bank/bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 60 / 20 / 20 stratified split: first hold out 20% test, then 25% of the rest (= 20% overall) for validation
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)
print("Train / Validation / Test rows:", len(X_train), "/", len(X_val), "/", len(X_test))

def make_pipeline(model):
    prep = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", prep), ("model", model)])

candidates = []
for k in (3, 5, 9):
    candidates.append((f"KNN (n_neighbors={k})", "KNN", {"n_neighbors": k},
                       make_pipeline(KNeighborsClassifier(n_neighbors=k))))
for d in (3, 5, 8):
    candidates.append((f"Decision Tree (max_depth={d})", "Decision Tree", {"max_depth": d},
                       make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42))))

print("\nValidation F1-scores of the six candidates:")
scores = []
for label, family, setting, pipe in candidates:
    pipe.fit(X_train, y_train)
    f = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    scores.append(f)
    print(f"  {label:<30} F1 = {f:.3f}")

best = max(range(len(scores)), key=lambda i: scores[i])
label, family, setting, best_pipe = candidates[best]
print("\nChosen classifier:", family)
print("Selected setting: ", setting, f"(validation F1 = {scores[best]:.3f})")

# Evaluate ONLY the chosen pipeline on the untouched test set
predicted = best_pipe.predict(X_test)
probability = best_pipe.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
p = precision_score(y_test, predicted, zero_division=0)
r = recall_score(y_test, predicted, zero_division=0)
f = f1_score(y_test, predicted, zero_division=0)
a = roc_auc_score(y_test, probability)

print("\nFinal TEST results for the chosen pipeline")
print("Confusion matrix (rows = actual, cols = predicted; order 0=no, 1=yes):")
print(cm)
print("Precision:", round(p, 3))
print("Recall:   ", round(r, 3))
print("F1-score: ", round(f, 3))
print("ROC-AUC:  ", round(a, 3))

tn, fp, fn, tp = cm.ravel()
print("\nConclusion:")
print(f"The chosen model missed {fn} of the {fn + tp} clients who actually subscribed (false negatives), "
      f"giving a recall of {r:.3f}.")
print("Each false negative is a lost customer, so for a marketing problem like this a low recall means many "
      "interested clients are never contacted. Since the 'yes' class is rare, accuracy alone hides this, "
      "and improving recall (e.g. class weights or a lower decision threshold) would be the next step.")