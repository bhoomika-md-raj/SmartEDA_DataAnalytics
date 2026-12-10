from sklearn.ensemble import IsolationForest

class AnomalyEngine:

    def __init__(self, df):

        features = df.select_dtypes(include=['int64','float64'])

        self.model = IsolationForest(contamination=0.1)
        self.model.fit(features)

    def predict(self, row):

        X = [[
            row.get("Performance",0),
            row.get("Satisfaction",0),
            row.get("Salary",0)
        ]]

        res = self.model.predict(X)[0]

        return "HIGH RISK" if res == -1 else "SAFE"
    