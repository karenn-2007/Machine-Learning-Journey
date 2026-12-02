import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# loading data
data = pd.DataFrame(pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/titanic.csv"))
data.info()

# separating features and target
numeric_cols = ["age", "siblings_spouces", "parents_children", "fare", "pclass"]
categoric_cols = ["sex", "embarked"]

X = data[numeric_cols + categoric_cols]
y = data["survived"]

