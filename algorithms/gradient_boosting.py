import numpy as np


# Our own realization

class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.eta = learning_rate
        self.max_depth = max_depth

    def fit(self, x: np.ndarray, y: np.ndarray):
        pass

    def predict(self, x):
        pass

