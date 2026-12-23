"""Lab 12 - train the rental estimate model and the alert classifier."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, fbeta_score,
                             mean_absolute_error, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CUTOFF = 100  # bicycles available in one hour (scenario from the lab sheet)
SEED = 42
APP_DIR = Path(__file__).resolve().parent
CATEGORY_COLUMNS = ["hr", "weekday", "mnth", "weathersit"]
NUMBER_COLUMNS = ["temp_c", "humidity"]
FLAG_COLUMNS = ["holiday", "workingday"]
FEATURES = CATEGORY_COLUMNS + NUMBER_COLUMNS + FLAG_COLUMNS


def load_data(path=None):
    data_path = Path(path) if path is not None else APP_DIR / "hour.csv"
    data = pd.read_csv(data_path)
    data.info()
    print("Missing values:\n", data.isna().sum())
    print("Duplicated rows:", data.duplicated().sum())
    print("Rows before cleaning:", len(data))
    data = data.drop_duplicates().sort_values(["dteday", "hr"]).reset_index(drop=True)
    data["temp_c"] = data["temp"] * 41
    data["humidity"] = data["hum"] * 100
    zero_humidity = data["humidity"] == 0
    print("Rows with 0% humidity:", zero_humidity.sum(),
          "on", list(data.loc[zero_humidity, "dteday"].unique()))
    # 0% humidity is a recording fault. Keep the row and let the imputer fill it.
    data.loc[zero_humidity, "humidity"] = float("nan")
    print("Rows after cleaning:", len(data))
    return data


def make_pipeline(model):
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    prepare = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
        ("number", numbers, NUMBER_COLUMNS),
        ("flag", "passthrough", FLAG_COLUMNS),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def scores(actual, predicted):
    return {"F2": fbeta_score(actual, predicted, beta=2),
            "Recall": recall_score(actual, predicted),
            "Precision": precision_score(actual, predicted),
            "Accuracy": accuracy_score(actual, predicted)}


def main():
    data = load_data()

    # Time order split: 60% train, 20% validation, last 20% test
    first_cut = int(len(data) * 0.60)
    second_cut = int(len(data) * 0.80)
    train = data.iloc[:first_cut]
    validation = data.iloc[first_cut:second_cut]
    test = data.iloc[second_cut:]

    for name, part in [("Train", train), ("Validation", validation), ("Test", test)]:
        label = (part["cnt"] >= CUTOFF).astype(int)
        print(f"{name}: {len(part)} rows, {part['dteday'].iloc[0]} to "
              f"{part['dteday'].iloc[-1]}, classes {label.value_counts().to_dict()}")

    print("\nTraining rentals by hour (mean, share at or above cutoff)")
    print(train.assign(alert=train["cnt"] >= CUTOFF)
          .groupby("hr")[["cnt", "alert"]].mean().round(2).to_string())

    x_train, x_val, x_test = train[FEATURES], validation[FEATURES], test[FEATURES]
    y_train, y_val, y_test = train["cnt"], validation["cnt"], test["cnt"]
    label_train = (y_train >= CUTOFF).astype(int)
    label_val = (y_val >= CUTOFF).astype(int)
    label_test = (y_test >= CUTOFF).astype(int)

    # Regression against a median baseline
    regression = make_pipeline(LinearRegression()).fit(x_train, y_train)
    baseline_value = y_train.median()
    print("\nBaseline (training median =", baseline_value, ") validation MAE:",
          round(mean_absolute_error(y_val, [baseline_value] * len(y_val)), 2))
    print("Linear Regression validation MAE:",
          round(mean_absolute_error(y_val, regression.predict(x_val)), 2))

    # Primary metric chosen before comparing: F2 (recall counts more than precision)
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=10,
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                random_state=SEED),
        "SVM (RBF)": SVC(C=1.0, kernel="rbf"),
    }
    fitted, table = {}, {}
    for name, model in classifiers.items():
        fitted[name] = make_pipeline(model).fit(x_train, label_train)
        table[name] = scores(label_val, fitted[name].predict(x_val))
    table["Always alert (reference)"] = scores(label_val, [1] * len(label_val))
    print("\nValidation scores\n", pd.DataFrame(table).T.round(3).to_string())

    best = max(classifiers, key=lambda name: table[name]["F2"])
    print("Selected classifier:", best)

    # Test rows are used only here
    estimate_test = regression.predict(x_test)
    alert_test = fitted[best].predict(x_test)
    print("\nTest MAE:", round(mean_absolute_error(y_test, estimate_test), 2))
    print("Test baseline MAE:",
          round(mean_absolute_error(y_test, [baseline_value] * len(y_test)), 2))
    print("Test scores:", {k: round(float(v), 3) for k, v in scores(label_test, alert_test).items()})
    print("Confusion matrix [[TN, FP], [FN, TP]]:\n", confusion_matrix(label_test, alert_test))
    print("Negative test estimates:", int((estimate_test < 0).sum()))

    model_dir = APP_DIR / "model"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "models.joblib"
    joblib.dump({
        "regression": regression,
        "classifier": fitted[best],
        "regression_name": "Linear Regression",
        "classifier_name": best,
        "features": FEATURES,
        "units": {"estimate": "rentals per hour", "temp_c": "°C", "humidity": "%"},
        "cutoff": CUTOFF,
        "class_labels": {0: "Below capacity - no extra bicycles needed",
                         1: "Alert - demand may reach capacity"},
        "temp_range": (round(float(train["temp_c"].min()), 2),
                       round(float(train["temp_c"].max()), 2)),
    }, model_path)
    print(f"Saved {model_path}")


if __name__ == "__main__":
    main()
