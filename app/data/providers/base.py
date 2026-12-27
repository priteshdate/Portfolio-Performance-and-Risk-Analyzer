
from abc import ABC, abstractmethod

import pandas as pd


class MarketDataProvider(ABC):

    @abstractmethod
    def fetch_prices(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """
        Fetch adjusted historical prices for multiple assets.

        Returns:
            DataFrame:
                Index   -> Trading dates
                Columns -> Asset symbols
                Values  -> Adjusted closing prices
        """
        pass
