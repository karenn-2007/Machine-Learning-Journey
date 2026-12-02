import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split


data = pd.DataFrame(pd.read_csv("C:/Users/VICTUS/Desktop/cleaned_datasets/titanic.csv"))
data.info()