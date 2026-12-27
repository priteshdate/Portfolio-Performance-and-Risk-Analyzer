
import pandas as pd
import pytest

from unittest.mock import patch

from app.data.providers.yahoo import YahooFinanceProvider


def test_fetch_prices_returns_adjusted_close_prices():

    symbols = ["RELIANCE.NS", "TCS.NS"]

    dates = pd.to_datetime([
        "2026-01-01",
        "2026-01-02",
        "2026-01-05",
    ])

    columns = pd.MultiIndex.from_product(
        [
            ["Close", "Open"],
            symbols,
        ]
    )

    market_data = pd.DataFrame(
        [
            [1200, 3200, 1190, 3190],
            [1210, 3220, 1200, 3210],
            [1220, 3230, 1210, 3220],
        ],
        index=dates,
        columns=columns,
    )

    with patch(
        "app.data.providers.yahoo.yf.download",
        return_value=market_data,
    ):

        provider = YahooFinanceProvider()

        result = provider.fetch_prices(
            symbols,
            "2026-01-01",
            "2026-01-06",
        )

    assert list(result.columns) == symbols
    assert result.shape == (3, 2)
    assert result.index.name == "Date"
    assert result.iloc[0, 0] == 1200
    assert result.iloc[0, 1] == 3200


def test_fetch_prices_rejects_empty_symbols():

    provider = YahooFinanceProvider()

    with pytest.raises(ValueError):
        provider.fetch_prices(
            [],
            "2026-01-01",
            "2026-01-06",
        )


def test_fetch_prices_rejects_empty_market_data():

    with patch(
        "app.data.providers.yahoo.yf.download",
        return_value=pd.DataFrame(),
    ):

        provider = YahooFinanceProvider()

        with pytest.raises(ValueError):
            provider.fetch_prices(
                ["RELIANCE.NS"],
                "2026-01-01",
                "2026-01-06",
            )
