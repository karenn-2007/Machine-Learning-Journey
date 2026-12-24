import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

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
    "XGBoost": {
        "model": XGBClassifier(random_state=42, n_jobs=-1, verbosity=0),
        "params": {
            "n_estimators": [100, 200, 300, 400],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [3, 4, 5, 6],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    },
    "LightGBM": {
        "model": LGBMClassifier(random_state=42, n_jobs=-1, verbosity=-1),
        "params": {
            "n_estimators": [100, 200, 300, 400],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [-1],
            "num_leaves": [7, 15, 31, 63],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "subsample_freq": [1],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    },
    "CatBoost": {
        "model": CatBoostClassifier(random_state=42, allow_writing_files=False, verbose=False, thread_count=-1),
        "params": {
            "iterations": [100, 200, 300, 400],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "depth": [3, 4, 5, 6],
            "l2_leaf_reg": [1, 3, 5, 7, 10],
            "random_strength": [0.5, 1, 2, 5],
            "bagging_temperature": [0.0, 0.5, 1.0],
            "rsm": [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = []
best_models = {}
for name, config in models.items():
    search = RandomizedSearchCV(
        estimator=config["model"],
        param_distributions=config["params"],
        cv=cv,
        n_iter=30,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
        refit=True
    )
    search.fit(X_tr, y_tr)

    best_models[name] = search.best_estimator_

    scores.append({
        "name": name,
        "best_roc_auc": search.best_score_
    })

print(pd.DataFrame(scores).set_index("name"))

# Randomized search results
# Top 1. CatBoost
# Top 2. XGBoost
# Top 3. LightGBM


# final test on test data

test_scores = []
for name, model in best_models.items():
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.4).astype(int)

    test_scores.append({
        "name": name,
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, prob),
    })

print("------- Models scores on test data -------")
print(pd.DataFrame(test_scores).set_index("name"))