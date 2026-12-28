
import pandas as pd
import pytest

from app.portfolio.metrics import (
    calculate_portfolio_returns,
    calculate_expected_portfolio_return,
    calculate_portfolio_variance,
    calculate_portfolio_volatility,
)


@pytest.fixture
def asset_returns():
    return pd.DataFrame({
        "STOCK_A": [0.01, 0.03, -0.01, 0.02],
        "STOCK_B": [0.02, -0.01, 0.04, 0.00]
    })


def test_calculate_portfolio_returns(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.6,
        "STOCK_B": 0.4
    })

    result = calculate_portfolio_returns(weights, asset_returns)

    expected = (
        asset_returns["STOCK_A"] * 0.6
        + asset_returns["STOCK_B"] * 0.4
    )

    pd.testing.assert_series_equal(
        result,
        expected,
        check_names=False
    )


def test_calculate_expected_portfolio_return(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.6,
        "STOCK_B": 0.4
    })

    result = calculate_expected_portfolio_return(weights, asset_returns)

    expected_returns = (
        asset_returns["STOCK_A"] * 0.6
        + asset_returns["STOCK_B"] * 0.4
    ).mean()

    assert result == pytest.approx(expected_returns)


def test_calculate_portfolio_variance(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.6,
        "STOCK_B": 0.4
    })

    result = calculate_portfolio_variance(weights, asset_returns)

    covariance_matrix = asset_returns.cov()
    weight_values = weights.to_numpy()

    expected = (
        weight_values
        @ covariance_matrix.to_numpy()
        @ weight_values
    )

    assert result == pytest.approx(expected)


def test_calculate_portfolio_volatility(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.6,
        "STOCK_B": 0.4
    })

    result = calculate_portfolio_volatility(weights, asset_returns)

    expected = calculate_portfolio_variance(weights, asset_returns) ** 0.5

    assert result == pytest.approx(expected)


def test_single_asset_weight_matches_asset_return_and_variance(asset_returns):
    weights = pd.Series({
        "STOCK_A": 1.0,
        "STOCK_B": 0.0
    })

    result = calculate_portfolio_returns(weights, asset_returns)

    pd.testing.assert_series_equal(
        result,
        asset_returns["STOCK_A"],
        check_names=False
    )

    portfolio_variance = calculate_portfolio_variance(
        weights,
        asset_returns
    )

    expected_variance = asset_returns["STOCK_A"].var()

    assert portfolio_variance == pytest.approx(expected_variance)


def test_invalid_weights_sum(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.7,
        "STOCK_B": 0.5
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_negative_weights(asset_returns):
    weights = pd.Series({
        "STOCK_A": 1.2,
        "STOCK_B": -0.2
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_missing_weights(asset_returns):
    weights = pd.Series({
        "STOCK_A": float("nan"),
        "STOCK_B": 1.0
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_mismatched_asset_names(asset_returns):
    weights = pd.Series({
        "STOCK_A": 0.5,
        "STOCK_C": 0.5
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_missing_returns_are_rejected(asset_returns):
    asset_returns.loc[0, "STOCK_A"] = float("nan")

    weights = pd.Series({
        "STOCK_A": 0.5,
        "STOCK_B": 0.5
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_non_numeric_returns_are_rejected(asset_returns):
    asset_returns["STOCK_A"] = asset_returns["STOCK_A"].astype(object)
    asset_returns.loc[0, "STOCK_A"] = "invalid"

    weights = pd.Series({
        "STOCK_A": 0.5,
        "STOCK_B": 0.5
    })

    with pytest.raises(ValueError):
        calculate_portfolio_returns(weights, asset_returns)


def test_variance_requires_two_observations():
    returns = pd.DataFrame({
        "STOCK_A": [0.05],
        "STOCK_B": [0.02]
    })

    weights = pd.Series({
        "STOCK_A": 0.5,
        "STOCK_B": 0.5
    })

    with pytest.raises(ValueError):
        calculate_portfolio_variance(weights, returns)
