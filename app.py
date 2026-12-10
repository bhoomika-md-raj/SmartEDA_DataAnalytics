import matplotlib
matplotlib.use("Agg")  # disable popup charts

from flask import Flask, render_template, request, redirect, url_for, session
import os
import pandas as pd

# ===== SERVICES =====
from services.eda_service import run_eda
from services.feature_engineering import preprocess_data
from services.ml_service import run_ml
from services.auto_clean_ai import SmartDataPreprocessor
from services.visual_service import generate_visuals


app = Flask(__name__)
app.secret_key = "dataanalytics"

UPLOAD_FOLDER = "data"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ================= LOAD DATA =================
def load_data(path):
    try:
        if not os.path.exists(path):
            return None

        ext = path.split(".")[-1].lower()

        if ext == "csv":
            try:
                return pd.read_csv(path)
            except:
                return pd.read_csv(path, encoding="latin1")

        elif ext in ["xls", "xlsx"]:
            return pd.read_excel(path)

        elif ext == "json":
            return pd.read_json(path)

        return None

    except Exception as e:
        print("LOAD ERROR:", e)
        return None


def get_data():
    path = session.get("file_path")
    if not path:
        return None
    return load_data(path)


# ================= HOME =================
@app.route("/")
def home():
    return render_template("upload.html")


# ================= UPLOAD =================
@app.route("/upload", methods=["POST"])
def upload():

    file = request.files.get("file")

    if not file or file.filename == "":
        return redirect(url_for("home"))

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    session["file_path"] = path

    return redirect(url_for("dashboard"))


# ================= DASHBOARD =================
@app.route("/dashboard")
def dashboard():

    df = get_data()
    if df is None or df.empty:
        return redirect(url_for("home"))

    return render_template(
        "dashboard.html",
        rows=df.shape[0],
        cols=df.shape[1],
        columns=df.columns.tolist()
    )


# ================= EDA =================
@app.route("/eda")
def eda_page():
    return render_template("eda.html")


@app.route("/eda/<action>")
def eda_action(action):

    df = get_data()

    if df is None or df.empty:
        return redirect(url_for("home"))

    try:

        result = run_eda(df, action)

        return render_template("eda_result.html", result=result)

    except Exception as e:

        return str(e)

# ================= VISUAL =================
@app.route("/visual", methods=["GET", "POST"])
def visual():

    df = get_data()

    if df is None or df.empty:
        return redirect(url_for("home"))

    try:

        # ================= FIRST LOAD =================
        if request.method == "GET":

            result = generate_visuals(df, library=None)

            return render_template(
                "visual.html",
                result=result
            )

        # ================= USER SUBMIT =================
        library = request.form.get("library")
        plot_type = request.form.get("plot_type")
        x_col = request.form.get("x_col")
        y_col = request.form.get("y_col")

        result = generate_visuals(
            df,
            library=library,
            plot_type=plot_type,
            x_col=x_col,
            y_col=y_col
        )

        return render_template(
            "visual.html",
            result=result
        )

    except Exception as e:
        return f"Visualization Error: {str(e)}"


# ================= ML =================
@app.route("/ml", methods=["GET"])
def ml():

    df = get_data()

    if df is None or df.empty:
        return redirect(url_for("home"))

    try:

        # ================= TARGET FROM DROPDOWN =================
        columns_list = df.columns.tolist()

        target = request.args.get("target")

        # default target = last column
        if not target or target not in df.columns:
            target = df.columns[-1]

        # ================= CLEAN TARGET DATA =================
        df = df[df[target].notna()]

        if df.shape[0] < 5:
            return "ML Error: Not enough data after cleaning"

        # ================= FEATURE ENGINEERING =================
        X, y, scaler, feature_names = preprocess_data(df, target)

        # ================= TRAIN MODELS =================
        results, best, plot, cm, model = run_ml(X, y)

        # ================= RENDER =================
        return render_template(
            "ml.html",
            results=results,
            best=best,
            plot=plot,
            cm=cm,
            columns=columns_list,
            selected_target=target
        )

    except Exception as e:
        return f"ML Error: {str(e)}"

#  ================= CLEAN =================
# =========================================================
# CLEAN PAGE
# =========================================================

@app.route("/clean")
def clean():

    df = get_data()

    if df is None or df.empty:
        return redirect(url_for("home"))

    try:

        processor = SmartDataPreprocessor()

        # ================================
        # ANALYZE DATASET
        # ================================
        recommendations = processor.analyze_dataset(df)

        # ================================
        # PREVIEW
        # ================================
        preview = df.head(10).to_html(
            classes="table table-bordered",
            index=False
        )

        # ================================
        # REPORT
        # ================================
        report = processor.report

        return render_template(
            "clean.html",

            rows=df.shape[0],
            cols=df.shape[1],

            preview=preview,
            recommendations=recommendations,
            report=report,

            columns=df.columns.tolist(),   # important for manual UI

            cleaning_done=False
        )

    except Exception as e:
        return f"Clean Page Error: {str(e)}"


# =========================================================
# PERFORM CLEANING (FULL FORM-BASED)
# =========================================================

@app.route("/perform_cleaning", methods=["POST"])
def perform_cleaning():

    df = get_data()

    if df is None or df.empty:
        return redirect(url_for("home"))

    try:

        processor = SmartDataPreprocessor()

        # ================================
        # GET USER ACTIONS
        # ================================
        actions = request.form.to_dict()

        # ================================
        # APPLY CLEANING
        # ================================
        cleaned_df, steps = processor.apply_cleaning(df, actions)

        # ================================
        # SAVE CLEANED FILE
        # ================================
        os.makedirs("static", exist_ok=True)

        output_file = "static/cleaned_data.csv"
        cleaned_df.to_csv(output_file, index=False)

        # ================================
        # RE-ANALYZE CLEANED DATA
        # ================================
        processor2 = SmartDataPreprocessor()
        recommendations = processor2.analyze_dataset(cleaned_df)
        report = processor2.report

        # ================================
        # PREVIEW
        # ================================
        preview = cleaned_df.head(10).to_html(
            classes="table table-bordered",
            index=False
        )

        return render_template(
            "clean.html",

            rows=cleaned_df.shape[0],
            cols=cleaned_df.shape[1],

            preview=preview,
            recommendations=recommendations,
            report=report,

            columns=cleaned_df.columns.tolist(),

            cleaning_done=True,
            steps=steps,
            file=output_file
        )

    except Exception as e:
        return f"Perform Cleaning Error: {str(e)}"


# =========================================================
# APPLY SINGLE ACTION (FOR MANUAL UI - AJAX)
# =========================================================

@app.route("/apply_action", methods=["POST"])
def apply_action():

    df = get_data()

    if df is None or df.empty:
        return {"error": "No data found"}

    try:

        processor = SmartDataPreprocessor()

        # ================================
        # INPUT FROM UI
        # ================================
        col = request.json["column"]
        action = request.json["action"]

        # ================================
        # APPLY SINGLE ACTION
        # ================================
        cleaned_df, steps = processor.apply_cleaning(
            df,
            {col: action}
        )

        # ================================
        # UPDATE STORED DATA
        # ================================
        set_data(cleaned_df)

        # ================================
        # NEW PREVIEW
        # ================================
        preview = cleaned_df.head(10).to_html(
            classes="table table-bordered",
            index=False
        )

        return {
            "preview": preview,
            "steps": steps
        }

    except Exception as e:
        return {"error": str(e)}

# ================= HOME REDIRECT =================
@app.route("/home")
def go_home():
    return redirect(url_for("home"))



# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)