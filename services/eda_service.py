import pandas as pd
import smarteda as eda


def run_eda(df, action):

    try:

        # ================= BASIC =================
        if action == "basic_eda":

            return {
                "type": "table",
                "data": {
                    "head": df.head().to_html(classes="table table-bordered"),
                    "shape": str(df.shape),
                    "columns": df.columns.tolist(),
                    "missing": df.isnull().sum().to_dict()
                }
            }

        # ================= OVERVIEW =================
        elif action == "overview":

            return {
                "type": "structured",
                "data": {
                    "shape": df.shape,
                    "info": str(df.info())
                }
            }

        # ================= MISSING =================
        elif action == "missing":

            return {
                "type": "structured",
                "data": df.isnull().sum().to_dict()
            }

        # ================= DUPLICATES =================
        elif action == "duplicates":

            return {
                "type": "structured",
                "data": int(df.duplicated().sum())
            }

        # ================= OUTLIERS =================
        elif action == "outliers":

            num = df.select_dtypes(include="number")

            q1 = num.quantile(0.25)
            q3 = num.quantile(0.75)

            iqr = q3 - q1

            outliers = ((num < (q1 - 1.5 * iqr)) |
                        (num > (q3 + 1.5 * iqr))).sum()

            return {
                "type": "structured",
                "data": outliers.to_dict()
            }

        # ================= CORRELATION =================
        elif action == "correlations":

            corr = df.select_dtypes(include="number").corr()

            return {
                "type": "structured",
                "data": corr.to_dict()
            }

        # ================= CATEGORICAL =================
        elif action == "categorical":

            cat = df.select_dtypes(include="object")

            return {
                "type": "structured",
                "data": {c: cat[c].value_counts().head(5).to_dict() for c in cat.columns}
            }

        # ================= SMARTEDA VISUALS (FIXED) =================
        elif action == "visuals":

            charts = eda.visualize(df, save_b64=True)

            return {
                "type": "visuals",
                "charts": charts
            }

        # ================= DEFAULT =================
        else:

            return {
                "type": "error",
                "data": "Invalid action"
            }

    except Exception as e:

        return {
            "type": "error",
            "data": str(e)
        }