import pandas as pd
from sklearn.datasets import load_iris
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error

# -------------------------------
# Linear Regression
# -------------------------------

X, y = make_regression(
    n_samples=100,
    n_features=1,
    noise=15,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)

pred = lr.predict(X_test)

print("Linear Regression")
print("Mean Squared Error:", mean_squared_error(y_test, pred))

# -------------------------------
# Logistic Regression
# -------------------------------

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

log_model = LogisticRegression(max_iter=200)

log_model.fit(X_train, y_train)

pred = log_model.predict(X_test)

print("\nLogistic Regression")
print("Accuracy:", accuracy_score(y_test, pred))

# -------------------------------
# Decision Tree
# -------------------------------

tree = DecisionTreeClassifier()

tree.fit(X_train, y_train)

pred = tree.predict(X_test)

print("\nDecision Tree")
print("Accuracy:", accuracy_score(y_test, pred))