
import pandas as pd
import pytest

from app.analytics.returns import (
    calculate_returns,
    calculate_mean_returns,
    calculate_volatility,
    annualize_volatility,
    calculate_covariance,
    calculate_correlation,
)


def test_calculate_returns():
    prices = pd.DataFrame({
        "RELIANCE": [100, 105, 102, 110]
    })

    returns = calculate_returns(prices)

    expected = [0.05, -0.028571, 0.078431]

    assert len(returns) == 3

    for actual, expected_value in zip(returns["RELIANCE"], expected):
        assert actual == pytest.approx(expected_value, abs=1e-5)


def test_missing_prices():
    prices = pd.DataFrame({
        "RELIANCE": [100, None, 110]
    })

    with pytest.raises(ValueError):
        calculate_returns(prices)


def test_zero_prices():
    prices = pd.DataFrame({
        "RELIANCE": [100, 0, 110]
    })

    with pytest.raises(ValueError):
        calculate_returns(prices)


def test_calculate_volatility():
    returns = pd.DataFrame({
        "STOCK_A": [0.04, 0.05, 0.06],
        "STOCK_B": [-0.10, 0.05, 0.20]
    })

    volatility = calculate_volatility(returns)

    assert volatility["STOCK_B"] > volatility["STOCK_A"]


def test_annualize_volatility():
    daily_volatility = pd.Series({
        "RELIANCE": 0.01,
        "TCS": 0.02
    })

    annual_volatility = annualize_volatility(daily_volatility)

    assert annual_volatility["RELIANCE"] == pytest.approx(0.158114)
    assert annual_volatility["TCS"] == pytest.approx(0.316228)


def test_calculate_covariance():
    returns = pd.DataFrame({
        "RELIANCE": [0.05, -0.03, 0.06, -0.02],
        "TCS": [0.04, -0.02, 0.05, -0.01]
    })

    covariance = calculate_covariance(returns)

    assert float(covariance.loc["RELIANCE", "TCS"]) > 0
    assert float(covariance.loc["RELIANCE", "RELIANCE"]) > 0


def test_calculate_correlation():
    returns = pd.DataFrame({
        "RELIANCE": [0.05, -0.03, 0.06, -0.02],
        "TCS": [0.04, -0.02, 0.05, -0.01],
        "HUL": [-0.04, 0.03, -0.05, 0.02]
    })

    correlation = calculate_correlation(returns)

    assert float(correlation.loc["RELIANCE", "TCS"]) > 0
    assert float(correlation.loc["RELIANCE", "HUL"]) < 0

    assert float(
        correlation.loc["RELIANCE", "RELIANCE"]
    ) == pytest.approx(1.0)


def test_calculate_mean_returns():
    returns = pd.DataFrame({
        "RELIANCE": [0.05, -0.02, 0.07],
        "TCS": [0.02, 0.04, 0.06]
    })

    mean_returns = calculate_mean_returns(returns)

    assert mean_returns["RELIANCE"] == pytest.approx(1 / 30)
    assert mean_returns["TCS"] == pytest.approx(0.04)
