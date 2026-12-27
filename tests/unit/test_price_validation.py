
import pandas as pd
import pytest

from app.data.validation import PriceDataValidator


def valid_prices():
    return pd.DataFrame(
        {
            "RELIANCE.NS": [1200, 1210, 1220],
            "TCS.NS": [3200, 3210, 3230],
        },
        index=pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-05",
        ]),
    )


def test_valid_prices_are_accepted():

    prices = valid_prices()

    result = PriceDataValidator.validate(prices)

    assert result.equals(prices)


def test_empty_dataset_is_rejected():

    with pytest.raises(ValueError, match="empty"):
        PriceDataValidator.validate(pd.DataFrame())


def test_missing_prices_are_rejected():

    prices = valid_prices()
    prices.iloc[1, 0] = float("nan")

    with pytest.raises(ValueError, match="Missing prices"):
        PriceDataValidator.validate(prices)


def test_non_positive_prices_are_rejected():

    prices = valid_prices()
    prices.iloc[1, 0] = 0

    with pytest.raises(ValueError, match="greater than zero"):
        PriceDataValidator.validate(prices)


def test_duplicate_dates_are_rejected():

    prices = valid_prices()
    prices.index = pd.to_datetime([
        "2026-01-01",
        "2026-01-01",
        "2026-01-05",
    ])

    with pytest.raises(ValueError, match="Duplicate trading dates"):
        PriceDataValidator.validate(prices)


def test_infinite_prices_are_rejected():

    prices = valid_prices()
    prices.iloc[1, 0] = float("inf")

    with pytest.raises(ValueError, match="Infinite"):
        PriceDataValidator.validate(prices)
