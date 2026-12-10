import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


def generate_visuals(
        df,
        library=None,
        plot_type=None,
        x_col=None,
        y_col=None
):

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # =====================================================
    # INITIAL RESPONSE (SEND COLUMN INFO ONLY)
    # =====================================================

    if library is None:

        return {
            "type": "empty",
            "charts": [],
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols
        }

    os.makedirs("static/plots", exist_ok=True)

    path = "static/plots/custom_plot.png"

    charts = []

    try:

        plt.figure(figsize=(8, 6))

        # =====================================================
        # MATPLOTLIB
        # =====================================================

        if library == "matplotlib":

            # ---------- LINE ----------
            if plot_type == "line":

                plt.plot(df[x_col], df[y_col])
                plt.title(f"Line Plot ({x_col} vs {y_col})")
                plt.xlabel(x_col)
                plt.ylabel(y_col)

            # ---------- SCATTER ----------
            elif plot_type == "scatter":

                plt.scatter(df[x_col], df[y_col])
                plt.title(f"Scatter Plot ({x_col} vs {y_col})")
                plt.xlabel(x_col)
                plt.ylabel(y_col)

            # ---------- HISTOGRAM ----------
            elif plot_type == "histogram":

                plt.hist(df[x_col])
                plt.title(f"Histogram ({x_col})")
                plt.xlabel(x_col)

            # ---------- BAR ----------
            elif plot_type == "bar":

                df[x_col].value_counts().head(10).plot(kind="bar")
                plt.title(f"Bar Plot ({x_col})")

        # =====================================================
        # SEABORN
        # =====================================================

        elif library == "seaborn":

            # ---------- HEATMAP ----------
            if plot_type == "heatmap":

                sns.heatmap(
                    df[num_cols].corr(),
                    annot=True
                )

                plt.title("Correlation Heatmap")

            # ---------- BOX ----------
            elif plot_type == "box":

                sns.boxplot(x=df[x_col])
                plt.title(f"Box Plot ({x_col})")

            # ---------- COUNT ----------
            elif plot_type == "count":

                sns.countplot(x=df[x_col])
                plt.title(f"Count Plot ({x_col})")

            # ---------- VIOLIN ----------
            elif plot_type == "violin":

                sns.violinplot(
                    x=df[x_col],
                    y=df[y_col]
                )

                plt.title(f"Violin Plot ({x_col} vs {y_col})")

        else:

            return {
                "type": "error",
                "error": "Invalid visualization library",
                "charts": [],
                "numeric_cols": num_cols,
                "categorical_cols": cat_cols
            }

        # =====================================================
        # SAVE PLOT
        # =====================================================

        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.savefig(path)
        plt.close()

        charts.append({
            "title": plot_type,
            "image": path
        })

        return {
            "type": "normal",
            "charts": charts,
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols
        }

    except Exception as e:

        return {
            "type": "error",
            "error": str(e),
            "charts": [],
            "numeric_cols": num_cols,
            "categorical_cols": cat_cols
        }