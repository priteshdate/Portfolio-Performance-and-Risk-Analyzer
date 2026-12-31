
import pandas as pd
import yfinance as yf
import logging
from datetime import timedelta

from app.data.providers.base import MarketDataProvider

logger = logging.getLogger(__name__)


class YahooFinanceProvider(MarketDataProvider):

    def fetch_prices(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> pd.DataFrame:

        if not symbols:
            raise ValueError("At least one asset symbol is required.")

        try:
            start_date = pd.Timestamp(start)
            end_date = pd.Timestamp(end)
        except (TypeError, ValueError) as error:
            raise ValueError("Yahoo Finance requires valid start and end dates.") from error
        if pd.isna(start_date) or pd.isna(end_date) or start_date >= end_date:
            raise ValueError("Yahoo Finance requires start date earlier than end date.")

        # Yahoo's end parameter is exclusive; include the user's selected calendar date.
        yahoo_end = (end_date + timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            data = yf.download(tickers=symbols, start=start_date.strftime("%Y-%m-%d"),
                               end=yahoo_end, auto_adjust=True, progress=False,
                               group_by="column", threads=False)
        except Exception as error:
            logger.exception("Yahoo Finance request failed for %s (%s to %s)", symbols, start, end)
            message = str(error).lower()
            if "rate" in message or "too many" in message or "429" in message:
                reason = "Yahoo Finance rate limit reached"
            else:
                reason = "Yahoo Finance network/request failure"
            raise RuntimeError(f"{reason} for ticker(s) {symbols}: {error}") from error

        if data.empty:
            logger.error("Yahoo Finance returned no rows for %s (%s to %s)", symbols, start, end)
            raise ValueError(f"No market data returned for ticker(s) {symbols} in {start} to {end}. "
                             "Check the Yahoo ticker and date range.")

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
                f"Missing market data for ticker(s): {sorted(missing_symbols)}. "
                "Check the Yahoo Finance symbols."
            )

        prices = prices[symbols].copy()

        prices.index = pd.to_datetime(prices.index)
        prices.index.name = "Date"

        prices = prices.sort_index()
        prices.columns.name = None

        # NSE and BSE can have different holiday calendars. Keep only trading
        # dates available for every selected asset so one exchange's holiday
        # does not make the whole portfolio fail validation.
        prices = prices.dropna(how="any")
        if prices.empty:
            raise ValueError(
                f"No common trading dates with prices for ticker(s): {symbols}."
            )

        return prices
