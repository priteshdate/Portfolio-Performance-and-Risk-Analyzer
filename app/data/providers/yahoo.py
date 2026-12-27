
import pandas as pd
import yfinance as yf

from app.data.providers.base import MarketDataProvider


class YahooFinanceProvider(MarketDataProvider):

    def fetch_prices(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:

        if not symbols:
            raise ValueError("At least one asset symbol is required.")

        data = yf.download(
            tickers=symbols,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            group_by="column",
        )

        if data.empty:
            raise ValueError("No market data was returned.")

        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            if "Close" not in data.columns:
                raise ValueError("Closing prices are unavailable.")

            prices = data[["Close"]].rename(
                columns={"Close": symbols[0]}
            )

        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=symbols[0])

        missing_symbols = set(symbols) - set(prices.columns)

        if missing_symbols:
            raise ValueError(
                f"Missing market data for: {sorted(missing_symbols)}"
            )

        prices = prices[symbols].copy()

        prices.index = pd.to_datetime(prices.index)
        prices.index.name = "Date"

        prices = prices.sort_index()
        prices.columns.name = None

        return prices
