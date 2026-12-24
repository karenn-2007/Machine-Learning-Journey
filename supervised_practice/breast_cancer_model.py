import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, precision_recall_curve
from sklearn.datasets import load_breast_cancer


# loading data
dataset = load_breast_cancer()

features = dataset.feature_names
data, target = dataset.data, 1 - dataset.target # because in default the positive class is M, but we want to find
# risk of being M, so now y = 1 if M and y = 0 if B

print(f"Data shape: {data.shape}")

x_train, x_test, y_train, y_test = train_test_split(
    data, target, test_size=0.25, random_state=2026, stratify=target
)

scaler  = StandardScaler()
model = LogisticRegression()

x_train_scaled = scaler.fit_transform(x_train)
model.fit(x_train_scaled, y_train)

print(f"Optimal weights: {model.coef_[0]}, intercept: {model.intercept_}")

# testing model in test data

x_test_scaled = scaler.transform(x_test)

p_test = model.predict_proba(x_test_scaled)[:, 1]
test_pred_outcome = (p_test >= 0.5).astype(int)

print(f"Real outcomes: {y_test[:10]}, predicted probability: {p_test[:10]}", end="\n\n")

# metrics

print(f"Model accuracy: {accuracy_score(y_test, test_pred_outcome)}")
print(f"Model confusion matrix: {confusion_matrix(y_test, test_pred_outcome)}")
print(f"Model log loss: {log_loss(y_test, p_test)}", end="\n\n")

# comparing trained model with baseline model

baseline_p = np.full(len(y_test), y_train.mean()) # dummy model that gives percantage of positive class outcomes
# as a probability
baseline_predictions = (baseline_p >= 0.5).astype(int)

print(f"Baseline accuracy: {accuracy_score(y_test, baseline_predictions)}")
print(f"Baseline confusion matrix: {confusion_matrix(y_test, baseline_predictions)}")
print(f"Baseline log-loss: {log_loss(y_test, baseline_p)}", end="\n\n")