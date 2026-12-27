import numpy as np
import pandas as pd


class PriceDataValidator:

    @staticmethod
    def validate(prices: pd.DataFrame) -> pd.DataFrame:

        if prices.empty:
            raise ValueError("Price dataset is empty.")

        if prices.columns.duplicated().any():
            raise ValueError("Duplicate asset symbols found.")

        if prices.index.duplicated().any():
            raise ValueError("Duplicate trading dates found.")

        if not prices.index.is_monotonic_increasing:
            raise ValueError("Trading dates must be in ascending order.")

        if not isinstance(prices.index, pd.DatetimeIndex):
            raise ValueError("Index must be a DatetimeIndex.")

        if prices.isnull().any().any():
            missing = prices.isnull().sum()
            missing = missing[missing > 0].to_dict()

            raise ValueError(
                f"Missing prices detected: {missing}"
            )

        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in prices.dtypes
        ):
            raise ValueError("All price columns must be numeric.")

        values = prices.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Infinite or invalid price values detected.")

        if (prices <= 0).any().any():
            raise ValueError("Prices must be greater than zero.")

        return prices.copy()
