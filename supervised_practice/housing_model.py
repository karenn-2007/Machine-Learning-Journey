import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error as mse, r2_score as r2

data = pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/housing.csv")
data = pd.DataFrame(data)

print(data.head())
data.info()
print(data.columns)

base_columns = ["land_size", "rooms", "bathrooms", "car_spots", "distance", "lattitude", "longtitude"]
target = data["price"]

experiments = {
    "base features": base_columns,
    "no lat/longitude": [f for f in base_columns if f not in ["lattitude", "longitude"]],
    "no car spots": [f for f in base_columns if f != "car_spots"],
    "no distance": [f for f in base_columns if f != "distance"],
    "no land size": [f for f in base_columns if f != "land_size"],
}

# rows = []
# for experiment, columns in experiments.items():
#     features = data[columns]
#     X_train, X_test, y_train, y_test = train_test_split(
#         features, target, test_size=0.25, random_state=7
#     )
#     model = make_pipeline(StandardScaler(), LinearRegression())
#     model.fit(X_train, y_train)
#
#     pred_train = model.predict(X_train)
#     pred_test = model.predict(X_test)
#
#     rows.append({
#         "experiment": experiment,
#         "train_rmse": np.sqrt(mse(y_train, pred_train)),
#         "train_r2": r2(y_train, pred_train),
#         "test_rmse": np.sqrt(mse(y_test, pred_test)),
#         "test_r2": r2(y_test, pred_test),
#     })
#
# result = pd.DataFrame(rows).sort_values(by="test_rmse")
# print(result[["experiment", "train_r2", "test_r2"]])


# the best features to train model with is base features

features = data[base_columns]

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.25, random_state=42
)

model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(X_train, y_train)

pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

print(f"Intercept: {model.named_steps["linearregression"].intercept_}")
print(f"Coefficients: {model.named_steps["linearregression"].coef_}")

print(f"Train: MSE={mse(y_train, pred_train)}, RMSE={np.sqrt(mse(y_train, pred_train))}, R2={r2(y_train, pred_train)}")
print(f"Test: MSE={mse(y_test, pred_test)}, RMSE={np.sqrt(mse(y_test, pred_test))}, R2={r2(y_test, pred_test)}")

# plotting

residuals_200 = y_test[:200] - pred_test[:200]

fig, ax = plt.subplots(2, 2, figsize=(13, 10))

# 1. Real price vs predicted price
ax[0, 0].scatter(y_test[:200], pred_test[:200])
limits = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
ax[0, 0].plot(limits, limits, linestyle="--", label="Perfect prediction")
ax[0, 0].set(xlabel="True price", ylabel="Predicted price")
ax[0, 0].legend()

# 2. Residual vs predicted price
ax[0, 1].scatter(pred_test[:200], residuals_200, alpha=0.7)
ax[0, 1].axhline(y=0, linestyle="--")
ax[0, 1].set(xlabel="Predicted price", ylabel="Residuals")

# 3. Residuals distribution
ax[1, 0].hist(residuals_200, bins=50, density=True)
ax[1, 0].set(xlabel="Residuals", ylabel="Density")

# 4. Coefficients bar chart

coef_series = pd.Series(data=model.named_steps["linearregression"].coef_, index=base_columns)
ax[1, 1].bar(coef_series.index, coef_series.values)
ax[1, 1].axhline(0, linestyle="--", color="black")

plt.tight_layout()
plt.show()