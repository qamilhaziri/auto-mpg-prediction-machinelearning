import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
import scipy.stats as stats

df = pd.read_csv('auto-mpgDataset.csv')

print(df.info())
print('\n')

df = df.replace('?', np.nan)
df[['horsepower']] = df[['horsepower']].astype(float)

dataset = df.dropna(axis=0,how='any')

print("Old data frame length:", len(df))
print("New data frame length:", len(dataset))
print("Rows with at least one missing value:", (len(df) - len(dataset)))

print(dataset.describe())

correlation_D = dataset.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_D, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Dataset Feature Correlation Matrix')
plt.show()


X = dataset[['weight','horsepower','acceleration','model year']]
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

y_train_pred = grid.predict(X_train)
y_test_pred = grid.predict(X_test)


train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\n y_train_pred: {y_train_pred}")
print(f"\n y_test_pred: {y_test_pred}")

print("\nEvaluation of the best model")
print(f"Train MSE: {train_mse:.4f}")
print(f"Test  MSE: {test_mse:.4f}")
print(f"Train R² : {train_r2:.4f}")
print(f"Test  R² : {test_r2:.4f}")

results = grid.cv_results_

degrees_tested = results["param_poly__degree"].data
mean_test_scores = -results["mean_test_score"]
std_test_scores = results["std_test_score"]
mean_train_scores = -results["mean_train_score"]

best_model = grid.best_estimator_
linear_model = best_model.named_steps["model"]

print("Intercept",linear_model.intercept_)
print("Coef",linear_model.coef_)

print("\nSummary")
for d, train_score, test_score in zip(degrees_tested, mean_train_scores, mean_test_scores):
    print(f"Degree={d:>2} | Mean Train MSE={train_score:.4f} | Mean CV MSE={test_score:.4f}")


residuals = y_test - y_test_pred

plt.figure(figsize=(14, 6))


plt.subplot(1, 2, 1)
plt.scatter(y_test_pred, residuals, alpha=0.5, color='#ff954f')
plt.axhline(y=0, color='black', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residual')
plt.title('Residuals vs Fitted Values')


plt.subplot(1, 2, 2)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot ')


plt.tight_layout()
plt.show()

new_car = pd.DataFrame({
    'weight': [4200],
    'horsepower': [220],
    'acceleration': [11],
    'model year': [70],
})

mpg_prediction = grid.predict(new_car)

print('\nPredicted MPG: ' ,mpg_prediction[0])


plt.figure(figsize=(8,6))

plt.scatter(y_test, y_test_pred, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red'
)

plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Actual vs Predicted")

plt.grid(True)

plt.show()


new_car = pd.DataFrame({
    'weight': [2200],
    'horsepower': [85],
    'acceleration': [15],
    'model year': [99],
})

mpg_prediction = grid.predict(new_car)

print('Predicted MPG: ' ,mpg_prediction[0])


