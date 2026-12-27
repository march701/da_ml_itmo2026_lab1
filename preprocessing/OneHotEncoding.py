class OneHotEncoding:
    def __init__(self, drop_first=True):
        self.columns_ = None
        self.drop_first = drop_first
        self.categories_ = {}

    def fit(self, data, columns):
        self.columns_ = columns

        for col in columns:
            self.categories_[col] = data[col].dropna().unique()

        return self

    def transform(self, data):
        result = data.copy()

        for col in self.columns_:
            categories = self.categories_[col]

            if self.drop_first:
                categories = categories[1:]

            for category in categories:
                result[f"{col}_{category}"] = (
                        result[col] == category
                ).astype(int)

        result = result.drop(columns=self.columns_)

        return result

    def fit_transform(self, data, columns):
        self.fit(data, columns)
        return self.transform(data)
