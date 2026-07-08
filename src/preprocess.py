import re
import pandas as pd


class DataPreprocessor:

    @staticmethod
    def clean_code(code):
        """
        Clean source code.
        """
        code = re.sub(r"\s+", " ", code)
        return code.strip()

    @staticmethod
    def clean_summary(summary):
        """
        Clean docstring/summary.
        """
        summary = re.sub(r"\s+", " ", summary)
        return summary.strip()

    def preprocess_dataframe(self, df):

        df = df.copy()

        # Remove missing values
        df = df.dropna()

        # Remove empty summaries
        df = df[df["summary"].str.strip() != ""]

        # Remove duplicates
        df = df.drop_duplicates()

        # Clean columns
        df["code"] = df["code"].apply(self.clean_code)
        df["summary"] = df["summary"].apply(self.clean_summary)

        return df