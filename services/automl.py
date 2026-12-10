from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
import pandas as pd

def detect_problem(y):
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
        return "regression"
    return "classification"

def run_automl(X, y):

    problem = detect_problem(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    results = {}

    if problem == "classification":

        models = {
            "RandomForest": RandomForestClassifier(),
            "Logistic": LogisticRegression(max_iter=1000)
        }

        for name, m in models.items():
            m.fit(X_train, y_train)
            preds = m.predict(X_test)
            results[name] = round(accuracy_score(y_test, preds), 4)

    else:

        models = {
            "RandomForestReg": RandomForestRegressor(),
            "Linear": LinearRegression()
        }

        for name, m in models.items():
            m.fit(X_train, y_train)
            preds = m.predict(X_test)
            results[name] = round(r2_score(y_test, preds), 4)

    return None, results