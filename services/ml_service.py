import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, confusion_matrix

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def run_ml(X, y):

    if X.shape[0] < 5:
        raise ValueError("Not enough data")

    # ================= AUTO DETECT PROBLEM =================
    is_classification = y.nunique() <= 20

    # ================= SPLIT =================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []
    best_model = None
    best_score = -999
    best_name = None

    cm_path = None
    plot_path = None

    # ================= MODELS =================
    if is_classification:

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier()
        }

        metric = accuracy_score

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(),
            "Random Forest": RandomForestRegressor()
        }

        metric = r2_score

    # ================= TRAIN ALL MODELS =================
    for name, model in models.items():

        try:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            score = metric(y_test, pred)

            results.append({
                "model": name,
                "score": round(score, 4)
            })

            if score > best_score:
                best_score = score
                best_model = model
                best_name = name

        except:
            results.append({
                "model": name,
                "score": "Error"
            })

    # ================= CONFUSION MATRIX =================
    if is_classification and best_model:

        pred = best_model.predict(X_test)
        cm = confusion_matrix(y_test, pred)

        os.makedirs("static", exist_ok=True)

        plt.figure()
        plt.imshow(cm, cmap="Blues")

        for i in range(len(cm)):
            for j in range(len(cm)):
                plt.text(j, i, cm[i][j], ha="center", va="center")

        cm_path = "static/cm.png"
        plt.savefig(cm_path)
        plt.close()

    # ================= GRAPH =================
    try:
        names = [r["model"] for r in results if isinstance(r["score"], float)]
        scores = [r["score"] for r in results if isinstance(r["score"], float)]

        if names:
            plt.figure()
            plt.bar(names, scores)

            plot_path = "static/ml_graph.png"
            plt.savefig(plot_path)
            plt.close()

    except:
        pass

    return results, {"model": best_name, "score": best_score}, plot_path, cm_path, best_model