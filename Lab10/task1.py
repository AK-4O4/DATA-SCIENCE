import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

# 1. Load data
df = pd.read_csv("Lab10/bank/bank.csv", sep=";")
print("Dataset rows:", len(df))

# 2. Features / target
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train/test rows:", len(X_train), "/", len(X_test))

# 3. Pipeline
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3)),
])
knn.fit(X_train, y_train)

# 4. Evaluation
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

print("\nConfusion matrix (rows = actual, cols = predicted; order 0=no, 1=yes):")
print(confusion_matrix(y_test, predicted))
print("Precision:", round(precision_score(y_test, predicted, zero_division=0), 3))
print("Recall:   ", round(recall_score(y_test, predicted, zero_division=0), 3))
print("F1-score: ", round(f1_score(y_test, predicted, zero_division=0), 3))
print("ROC-AUC:  ", round(roc_auc_score(y_test, probability), 3))

print("\nExplanation:")
print("False Positive: the model predicts a client will subscribe, but they do not - the bank wastes a call/offer on an uninterested client.")
print("False Negative: the model predicts a client will not subscribe, but they would have - the bank misses a real customer and lost revenue.")