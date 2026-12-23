import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# reading file
data = pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/simulated_bank.csv")
print(data.head())

X, y = data.drop(columns="default"), data["default"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


models = {
    "XGBoost": XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3,
        random_state=42, verbosity=0
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=100, learning_rate=0.1, num_leaves=7,
        random_state=42, verbose=0
    ),
    "CatBoost": CatBoostClassifier(
        iterations=100, learning_rate=0.1, depth=3,
        random_state=42, allow_writing_files=False, verbose=False
    ),
}


# cross validation

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = ["accuracy", "precision", "recall", "roc_auc"]

rows = []
for name, model in models.items():
    scores = cross_validate(
        model, X_tr, y_tr,
        cv=cv, scoring=scoring,
        n_jobs=-1, verbose=False
    )
    row = {"name": name}
    for metric in scoring:
        row[metric] = scores[f"test_{metric}"].mean()
    rows.append(row)

results = pd.DataFrame(rows).round(3).set_index("name")
print(results)