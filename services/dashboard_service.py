def get_dashboard_data(df):

    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "columns": df.columns.tolist()
    }