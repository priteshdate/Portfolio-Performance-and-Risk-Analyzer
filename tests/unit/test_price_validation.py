import numpy as np
import pandas as pd
import pytest

from app.data.validation import PriceDataValidator


def valid_prices():
    return pd.DataFrame(
        {"RELIANCE": [100, 105, 110]},
        index=pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-05"
        ])
    )


def test_valid_prices_are_accepted():
    prices = valid_prices()

    result = PriceDataValidator.validate(prices)

    pd.testing.assert_frame_equal(result, prices)


def test_empty_prices_are_rejected():
    prices = pd.DataFrame()

    with pytest.raises(ValueError, match="empty"):
        PriceDataValidator.validate(prices)


def test_duplicate_symbols_are_rejected():
    prices = pd.DataFrame(
        [[100, 200], [105, 205]],
        columns=["RELIANCE", "RELIANCE"],
        index=pd.to_datetime(["2026-01-01", "2026-01-02"])
    )

    with pytest.raises(ValueError, match="Duplicate asset"):
        PriceDataValidator.validate(prices)


def test_duplicate_dates_are_rejected():
    prices = valid_prices()
    prices.index = pd.to_datetime([
        "2026-01-01",
        "2026-01-01",
        "2026-01-05"
    ])

    with pytest.raises(ValueError, match="Duplicate trading"):
        PriceDataValidator.validate(prices)


def test_unsorted_dates_are_rejected():
    prices = valid_prices().iloc[::-1]

    with pytest.raises(ValueError, match="ascending"):
        PriceDataValidator.validate(prices)


def test_non_datetime_index_is_rejected():
    prices = pd.DataFrame({"RELIANCE": [100, 105, 110]})

    with pytest.raises(ValueError, match="DatetimeIndex"):
        PriceDataValidator.validate(prices)


def test_missing_prices_are_rejected():
    prices = valid_prices()
    prices.iloc[1, 0] = np.nan

    with pytest.raises(ValueError, match="Missing prices"):
        PriceDataValidator.validate(prices)


def test_non_numeric_prices_are_rejected():
    prices = valid_prices().astype(object)
    prices.iloc[0, 0] = "invalid"

    with pytest.raises(ValueError, match="numeric"):
        PriceDataValidator.validate(prices)


def test_infinite_prices_are_rejected():
    prices = valid_prices().astype(float)
    prices.iloc[1, 0] = float("inf")

    with pytest.raises(ValueError, match="Infinite"):
        PriceDataValidator.validate(prices)


def test_zero_prices_are_rejected():
    prices = valid_prices()
    prices.iloc[1, 0] = 0

    with pytest.raises(ValueError, match="greater than zero"):
        PriceDataValidator.validate(prices)


def test_negative_prices_are_rejected():
    prices = valid_prices()
    prices.iloc[1, 0] = -10

    with pytest.raises(ValueError, match="greater than zero"):
        PriceDataValidator.validate(prices)
