import pandas as pd
import numpy as np
import matplotlib.pyplot as ptl
from sklearn.linear_model import LinearRegression

dataset = pd.read_csv('auto-mpgDataset.csv')
dataset = dataset.replace('?', np.nan)

nd = dataset.dropna(axis=0,how='any')

print("Old data frame length:", len(dataset))
print("New data frame length:", len(nd))
print("Rows with at least one missing value:", (len(dataset) - len(nd)))