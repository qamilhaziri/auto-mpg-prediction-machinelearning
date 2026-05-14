import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv('auto-mpgDataset.csv')
df = df.replace('?', np.nan)
df[['horsepower']] = df[['horsepower']].astype(float)

dataset = df.dropna(axis=0,how='any')

print("Old data frame length:", len(df))
print("New data frame length:", len(dataset))
print("Rows with at least one missing value:", (len(dataset) - len(dataset)))

print(dataset.head())
print(dataset.describe())

correlation_D = dataset.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_D, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Dataset Feature Correlation Matrix')
plt.show()

print(dataset['horsepower'].dtype)

X = dataset[['cylinders','horsepower','acceleration','model year']]
y = dataset['mpg']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=42)

pipeline = Pipeline([
    ("poly", PolynomialFeatures(include_bias=False)),
    ("model", LinearRegression())
])

param_grid = {
    'poly__degree': [1,2,3,4,5,6,8,10,12,15]
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    refit=True,
    return_train_score=True
)

grid.fit(X_train, y_train)

print("The best parameter:", grid.best_params_)
print("Best score (neg MSE):", grid.best_score_)
