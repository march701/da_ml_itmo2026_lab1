class StandardScaler:
    def __init__(self):
        self.mean = None
        self.standard_deviation = None
        self.columns = None

    def fit(self, data, columns):
        self.columns = columns

        self.mean = data[columns].mean()
        self.standard_deviation = data[columns].std(ddof=0)

        self.standard_deviation[self.standard_deviation == 0] = 1

        return self

    def transform(self, data):
        if self.mean is None or self.standard_deviation is None:
            raise RuntimeError("Scaler is not fitted")

        result = data.copy()

        result[self.columns] = (result[self.columns] - self.mean) / self.standard_deviation

        return result

    def fit_transform(self, data, columns):
        return self.fit(data, columns).transform(data)
