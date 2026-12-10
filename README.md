# SmartEDA – Smart Data Analytics and Machine Learning System

A web-based platform that automates the complete data analytics workflow, from raw data upload to predictive model building. Users can clean data, explore it visually, and train machine learning models through a simple interface, with no coding required.

**Duration:** January 2026 – May 2026

## Features

### Automated Data Cleaning
- Detects missing values, duplicates, inconsistent data types, and outliers
- Recommends cleaning actions such as imputation, removal, and type correction
- Lets users apply actions per column and see a live preview of the cleaned data
- Logs every cleaning step for transparency and reproducibility

### Exploratory Data Analysis (EDA)
- Statistical summaries, correlation analysis, and distribution insights
- Interactive visualizations: histograms, box plots, scatter plots, heatmaps
- Dashboard that brings key findings together in one view

### Machine Learning
- Classification and regression support
- Trains and compares multiple algorithms automatically
- Evaluates models with accuracy, precision, recall, F1-score, RMSE, and R²

### Feature Engineering
- Encoding of categorical variables
- Scaling and normalization
- Feature selection

## Project Structure

```
SmartEDA_DataAnalytics/
├── app.py
├── services/
│   ├── loader.py
│   ├── preprocess.py
│   ├── eda_service.py
│   ├── feature_engineering.py
│   ├── anomaly.py
│   ├── automl.py
│   ├── ml_service.py
│   └── dashboard_service.py
├── templates/
├── data/
└── reports/
```

## Tech Stack

Python, Flask, Pandas, NumPy, Scikit-learn, Bootstrap, HTML/CSS, JavaScript

## Installation

```bash
git clone https://github.com/bhoomika-md-raj/SmartEDA_DataAnalytics.git
cd SmartEDA_DataAnalytics
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser, upload a dataset, and move through cleaning, EDA, and model training.

## Outcome

Reduces the time spent on repetitive preprocessing and model experimentation, and supports faster, more reliable data-driven decisions.