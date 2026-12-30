"""The custom steps of the preprocessing pipeline built in 04b-preprocessing-pipeline.ipynb.

They live in a module because a saved pipeline stores only their names, not their code:
whoever loads it must be able to import them.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def parse_date_strings(X: pd.DataFrame, date_column: str = "date", output_column: str = "date_parsed") -> pd.DataFrame:
    X = X.copy()
    X[output_column] = pd.to_datetime(X[date_column].str[:8], format="%Y%m%d")
    return X


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """
    Feature engineering transformer for house price prediction.

    Creates derived features and drops non-predictive columns.

    Attributes
    ----------
    min_date_ : Timestamp
        Minimum date from training data. Used to compute days_since_start
        from the same origin in every split.

    Notes
    -----
    Features created:

    - days_since_start: Days since min_date_ (temporal trend)
    - house_age: Age of house at sale time
    - was_renovated: Binary indicator
    - years_since_renovation: Years since last renovation
    - basement_ratio: sqft_basement / sqft_living
    - living_vs_neighbors: sqft_living / sqft_living15
    - lot_vs_neighbors: sqft_lot / sqft_lot15

    Columns dropped: id, date, date_parsed, zipcode, yr_built, yr_renovated
    """

    def fit(self, X: pd.DataFrame, y=None):
        """
        Learn reference values from training data.

        Stores min_date_ to ensure consistent days_since_start across splits.
        """
        # Validate required columns
        required = ["date_parsed", "yr_built", "yr_renovated", "sqft_basement",
                    "sqft_living", "sqft_living15", "sqft_lot", "sqft_lot15"]
        missing = set(required) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Store minimum date from TRAINING data to calculate days_since_start
        self.min_date_ = X["date_parsed"].min()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature engineering transformations.

        Uses fitted min_date_ for days_since_start calculation.
        """
        X = X.copy()

        # Temporal feature: days since training start
        # Uses fitted min_date_ (NOT recomputed from X)
        X["days_since_start"] = (X["date_parsed"] - self.min_date_).dt.days

        # Age features
        sale_year = X["date_parsed"].dt.year
        X["house_age"] = sale_year - X["yr_built"]
        X["was_renovated"] = (X["yr_renovated"] > 0).astype(int)
        X["years_since_renovation"] = np.where(
            X["yr_renovated"] > 0,
            sale_year - X["yr_renovated"],
            0
        )

        # Ratio features
        X["basement_ratio"] = X["sqft_basement"] / X["sqft_living"].replace(0, 1)
        X["living_vs_neighbors"] = X["sqft_living"] / X["sqft_living15"].replace(0, 1)
        X["lot_vs_neighbors"] = X["sqft_lot"] / X["sqft_lot15"].replace(0, 1)

        # Drop non-predictive columns
        columns_to_drop = [
            "id",           # Property identifier
            "date",         # Original string format
            "date_parsed",  # Used for feature engineering only
            "zipcode",      # Left out for simplicity (we keep lat/long)
            "yr_built",     # Replaced by house_age
            "yr_renovated", # Replaced by was_renovated, years_since_renovation
        ]
        X = X.drop(columns=columns_to_drop)

        return X
