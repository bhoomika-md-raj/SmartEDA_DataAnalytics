import smarteda

class SmartEDAService:

    def basic(self, df): return smarteda.basic_eda(df)
    def missing(self, df): return smarteda.missing(df)
    def duplicates(self, df): return smarteda.duplicates(df)
    def outliers(self, df): return smarteda.outliers(df)
    def correlation(self, df): return smarteda.correlations(df)
    def distribution(self, df): return smarteda.distributions(df)
    def categorical(self, df): return smarteda.categorical(df)
    def timeseries(self, df): return smarteda.timeseries(df)
    def suggestions(self, df): return smarteda.suggestions(df)
    def visualize(self, df): return smarteda.visualize(df, save_b64=True)